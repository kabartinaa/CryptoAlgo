import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv, global_mean_pool
import xgboost as xgb
import pickle
import sys
import os
from sklearn.preprocessing import LabelEncoder
from collections import Counter
from typing import Dict, Any, List, Optional

# Set device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# --- CONFIG & CONSTANTS (Must match training scripts) ---
GNN_INPUT_DIM = 54      
GNN_HIDDEN_DIM = 128
GNN_NUM_LAYERS = 4
LSTM_EMBED_DIM = 32
LSTM_HIDDEN_DIM = 64
NUM_LAYERS = 1          # LSTM layers
MAX_OPCODE_ID = 50      # max ID used for GNN one-hot
MAX_SEQ_LEN = 256       # max length for LSTM sequence
DATA_PATH = "tcl_crypto_dataset_3000.json" 

# --- 1. GNN Model Class (Fixed to match 'fc_algo' checkpoint key) ---
class GNNModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_classes=10, num_layers=3, dropout=0.3):
        super(GNNModel, self).__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.convs.append(GCNConv(hidden_dim, hidden_dim // 2))
        self.dropout = nn.Dropout(dropout)
        self.fc_algo = nn.Linear(hidden_dim // 2, num_classes) 
        
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        intermediate_output = []
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index); 
            x = F.relu(x); 
            x = self.dropout(x)
            intermediate_output.append(x.mean().item()) # Capture mean activation
            
        x = self.convs[-1](x, edge_index)
        x_pooled = global_mean_pool(x, batch)
        
        logits = self.fc_algo(x_pooled)
        
        return (intermediate_output, F.log_softmax(logits, dim=-1))

# --- 2. LSTM Model Class ---
class OpcodeLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_classes, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim, hidden_size=hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0, bidirectional=False,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        
        _, (hn, _) = self.lstm(emb)
        last_hidden = hn[-1] # The hidden state of the last layer
        
        last_hidden = self.dropout(last_hidden)
        
        logits = self.fc(last_hidden)
        
        return (last_hidden.mean().item(), logits)

# --- Helper Functions ---

def prepare_gnn_input(sample: Dict[str, Any], le: LabelEncoder) -> Data:
    """Converts a single sample dictionary into a PyTorch Geometric Data object."""
    graph = sample.get('graph', {})
    node_features = []
    
    if not graph.get('nodes'):
        return Data(x=torch.zeros((1, GNN_INPUT_DIM), dtype=torch.float), edge_index=torch.tensor([[], []], dtype=torch.long), y=torch.tensor(0), num_nodes=1)

    for node in graph['nodes']:
        basic_block_len = len(node.get('basic_block', []))
        func_len = len(node.get('functions_used', []))
        opcode_ids = node.get('opcode_ids', [])
        
        avg_opcode = np.mean(opcode_ids) if opcode_ids else 0
        opcode_diversity = len(set(opcode_ids)) / max(1, len(opcode_ids))
        
        first_opcode = min(opcode_ids[0], MAX_OPCODE_ID - 1) if opcode_ids else 0
        opcode_onehot = [0.0] * MAX_OPCODE_ID
        opcode_onehot[first_opcode] = 1.0
        
        features = [basic_block_len, func_len, avg_opcode, opcode_diversity] + opcode_onehot
        if len(features) != GNN_INPUT_DIM:
             features = features[:GNN_INPUT_DIM] + [0.0] * (GNN_INPUT_DIM - len(features))
             
        node_features.append(features)
    
    x = torch.tensor(node_features, dtype=torch.float)
    edge_index_list = graph.get('edges', [])
    if edge_index_list:
        edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.tensor([[], []], dtype=torch.long)
    y_placeholder = torch.tensor(0, dtype=torch.long)
    
    return Data(x=x, edge_index=edge_index, y=y_placeholder, num_nodes=len(node_features))

def prepare_basic_features_input(sample: Dict[str, Any]) -> pd.DataFrame:
    """Converts a single sample's features into a Pandas DataFrame row for XGBoost/OCSVM."""
    xf = sample.get("xgboost_features", {})
    if not xf:
        # Create a default row with zeros if features are missing
        row = {
            "num_basic_blocks": 0, "num_edges": 0, "crypto_calls": 0,
            "data_flow_complexity": 0, "branch_density": 0, "loop_count": 0,
            "unique_opcodes": 0, "num_functions": 0,
        }
    else:
        row = {
            "num_basic_blocks": xf.get("num_basic_blocks", 0),
            "num_edges": xf.get("num_edges", 0),
            "crypto_calls": xf.get("crypto_calls", 0),
            "data_flow_complexity": xf.get("data_flow_complexity", 0),
            "branch_density": xf.get("branch_density", 0),
            "loop_count": xf.get("loop_count", 0),
            "unique_opcodes": xf.get("unique_opcodes", 0),
            "num_functions": len(sample.get("function_list", [])),
        }
    return pd.DataFrame([row])

def pad_sequence(sequence: List[int], max_len: int) -> torch.Tensor:
    """Pads or truncates opcode sequence for LSTM input."""
    if len(sequence) >= max_len:
        return torch.tensor(sequence[:max_len], dtype=torch.long).unsqueeze(0)
    else:
        padding_needed = max_len - len(sequence)
        padded_sequence = sequence + [0] * padding_needed 
        return torch.tensor(padded_sequence, dtype=torch.long).unsqueeze(0)

# --- 3. Model Loading Function ---

def initialize_models(le: LabelEncoder, vocab_size: int) -> Dict[str, Any]:
    models = {}
    num_classes = len(le.classes_)

    # This block requires all four model files to be present
    try:
        # Load OC-SVM Model and Scaler
        with open("ocsvm.pkl", "rb") as f:
            ocsvm_bundle = pickle.load(f)
        models["ocsvm_model"] = ocsvm_bundle["model"]
        models["ocsvm_scaler"] = ocsvm_bundle["scaler"]

        # Load GNN Model
        gnn_model = GNNModel(GNN_INPUT_DIM, GNN_HIDDEN_DIM, num_classes, GNN_NUM_LAYERS).to(DEVICE)
        checkpoint = torch.load('best_gnn_model.pt', map_location=DEVICE)
        model_keys = set(gnn_model.state_dict().keys()) 
        filtered_checkpoint = {k: v for k, v in checkpoint.items() if k in model_keys}
        gnn_model.load_state_dict(filtered_checkpoint, strict=True)
        gnn_model.eval()
        models["gnn_model"] = gnn_model

        # Load LSTM Model
        lstm_model = OpcodeLSTM(vocab_size, LSTM_EMBED_DIM, LSTM_HIDDEN_DIM, NUM_LAYERS, num_classes).to(DEVICE)
        lstm_checkpoint = torch.load('best_lstm_model.pt', map_location=DEVICE)
        lstm_state_dict = lstm_checkpoint.get('model_state_dict', lstm_checkpoint) 
        lstm_model.load_state_dict(lstm_state_dict)
        lstm_model.eval()
        models["lstm_model"] = lstm_model

        # Load XGBoost Model
        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model("xgboost_crypto.json")
        models["xgb_model"] = xgb_model
        
        print("All four models (GNN, LSTM, XGBoost, OC-SVM) loaded successfully.")

    except FileNotFoundError as e:
        raise Exception(f"Model or required file not found. Ensure all files are present: {e}")
    except Exception as e:
        raise Exception(f"An error occurred during model loading: {e}")

    return models

# --- 4. Core Prediction Function ---

def analyze_crypto_sample(sample: Dict[str, Any], le: LabelEncoder, vocab_size: int, models: Dict[str, Any]) -> Dict[str, Any]:
    """
    Runs a single structured sample through all loaded models and provides step-by-step traceability.
    """
    results = {}
    
    gnn_model = models["gnn_model"]
    lstm_model = models["lstm_model"]
    xgb_model = models["xgb_model"]
    ocsvm_model = models["ocsvm_model"]
    ocsvm_scaler = models["ocsvm_scaler"]
    
    results["TRACE"] = {}

    # --- 1. GNN Prediction (Graph Structure) ---
    try:
        gnn_data = prepare_gnn_input(sample, le).to(DEVICE)
        gnn_batch = Batch.from_data_list([gnn_data])
        
        with torch.no_grad():
            intermediate_outputs, output = gnn_model(gnn_batch)
            prediction_idx = output.argmax(dim=1).item()
            prediction_algo = le.inverse_transform([prediction_idx])[0]
            
            results["GNN_Algo_Prediction"] = prediction_algo
            
            results["TRACE"]["GNN"] = {
                "Input_Shape": list(gnn_data.x.shape),
                "Processing_Steps": [f"Conv Layer {i+1} Mean Activation: {mean_val:.4f}" for i, mean_val in enumerate(intermediate_outputs)],
                "Final_Logits_Mean": output.mean().item(),
                "Predicted_Algorithm": prediction_algo,
            }
    except Exception as e:
        results["GNN_Algo_Prediction"] = "ERROR"
        results["TRACE"]["GNN"] = {"Error": str(e)}

    # --- 2. LSTM Prediction (Opcode Sequence) ---
    try:
        opcode_sequence = sample.get("opcode_sequence_numeric", [])
        lstm_input = pad_sequence(opcode_sequence, MAX_SEQ_LEN).to(DEVICE)
        
        with torch.no_grad():
            hidden_mean, output = lstm_model(lstm_input)
            prediction_idx = output.argmax(dim=1).item()
            prediction_algo = le.inverse_transform([prediction_idx])[0]
            
            results["LSTM_Algo_Prediction"] = prediction_algo
            
            results["TRACE"]["LSTM"] = {
                "Input_Sequence_Length": len(opcode_sequence),
                "Processing_Steps": [
                    f"Embedding Layer Output (Dim: {LSTM_EMBED_DIM})",
                    f"LSTM Hidden State Mean (Dim: {LSTM_HIDDEN_DIM}): {hidden_mean:.4f}",
                    "FC Layer for classification"
                ],
                "Final_Logits_Mean": output.mean().item(),
                "Predicted_Algorithm": prediction_algo,
            }
    except Exception as e:
        results["LSTM_Algo_Prediction"] = "ERROR"
        results["TRACE"]["LSTM"] = {"Error": str(e)}

    # --- 3. XGBoost & OC-SVM Predictions (Structural Features) ---
    try:
        X_df = prepare_basic_features_input(sample)
        X_features = X_df.values[0] # Numpy array of features
        X_scaled = ocsvm_scaler.transform(X_df)
        
        # XGBoost Prediction (Multiclass)
        xgb_prediction_idx = xgb_model.predict(X_df)[0]
        xgb_prediction_proba = xgb_model.predict_proba(X_df)[0]
        xgb_prediction_algo = le.inverse_transform([xgb_prediction_idx])[0]
        
        results["XGBoost_Algo_Prediction"] = xgb_prediction_algo

        # OC-SVM Prediction (Standard/Proprietary)
        ocsvm_decision_score = ocsvm_model.decision_function(X_scaled)[0]
        ocsvm_prediction = ocsvm_model.predict(X_scaled)[0]
        ocsvm_type = "Standard" if ocsvm_prediction == 1 else "Proprietary"
        results["OCSVM_Standard_Detection"] = ocsvm_type
        
        results["TRACE"]["XGBoost/OCSVM"] = {
            "Input_Features": list(X_features),
            "Processing_Steps": [
                f"Features Scaled for OC-SVM (by {len(X_features)} dimensions)",
                f"XGBoost Prediction Probability Max: {xgb_prediction_proba.max():.4f}",
                f"OC-SVM Decision Score: {ocsvm_decision_score:.4f}"
            ],
            "XGBoost_Predicted_Algorithm": xgb_prediction_algo,
            "OCSVM_Predicted_Type": ocsvm_type,
            "OCSVM_Decision_Score": ocsvm_decision_score
        }
        
    except Exception as e:
        results["XGBoost_Algo_Prediction"] = "ERROR"
        results["OCSVM_Standard_Detection"] = "ERROR"
        results["TRACE"]["XGBoost/OCSVM"] = {"Error": str(e)}

    # --- 4. Consensus ---
    
    algo_predictions = [
        p for k, p in results.items() if "Algo_Prediction" in k and not str(p).startswith("ERROR")
    ]
    
    if algo_predictions:
        algo_counts = Counter(algo_predictions)
        consensus_algo, consensus_count = algo_counts.most_common(1)[0]
        
        results["Final_Consensus_Algorithm"] = consensus_algo
        results["Consensus_Majority_Count"] = consensus_count
        
        results["TRACE"]["Consensus"] = {
            "Voters": list(algo_counts.keys()),
            "Majority_Vote": consensus_algo,
            "Vote_Count": consensus_count,
            "Final_Decision": f"The algorithm is classified as {consensus_algo} by {consensus_count} out of {len(algo_predictions)} classification models.",
        }
    else:
        results["Final_Consensus_Algorithm"] = "NO CONSENSUS (All Models Failed)"
        results["Consensus_Majority_Count"] = 0
        results["TRACE"]["Consensus"] = {"Error": "No valid algorithm predictions to form consensus."}
    
    # --- 5. Feature Insight ---
    results["Protocol_Hint"] = sample.get("protocol_hint", "None")
    results["Functions_Detected"] = sample.get("function_list", ["None detected"])

    return results

# -------------------------------------------------------------
# --- WEB INTEGRATION BRIDGE (The function web_app.py calls) ---
# -------------------------------------------------------------

# Initialize globals
GLOBAL_MODELS = None
le = None
vocab_size = None

try:
    # 1. Load LabelEncoder (le) and Vocabulary Size
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"FATAL: Dataset file not found at {DATA_PATH}. Cannot initialize LabelEncoder.")
        
    with open(DATA_PATH, "r") as f:
        full_dataset = json.load(f)
        
    labels = [s.get("algorithm_name", "UNKNOWN") for s in full_dataset]
    le = LabelEncoder()
    le.fit(labels)
    
    all_ids = []; [all_ids.extend(s.get("opcode_sequence_numeric", [])) for s in full_dataset]
    vocab_size = max(all_ids) + 1 if all_ids else 1000 
    
    # 2. Initialize all models globally for fast execution
    GLOBAL_MODELS = initialize_models(le, vocab_size)

except Exception as e:
    print(f"FATAL SETUP ERROR in integration4.py: {e}")
    GLOBAL_MODELS = None


def run_integration(file_content: str) -> Dict[str, Any]:
    """The function called by web_app.py to run the full crypto analysis."""
    
    if GLOBAL_MODELS is None:
        return {"status": "error", "message": "Backend models failed to load at startup. Check console for details."}
        
    try:
        # Load the raw features from the uploaded JSON string
        extracted_features = json.loads(file_content)
        
        # Structure the input sample
        input_sample = {
            "id": "Uploaded File",
            "algorithm_name": "UNKNOWN", 
            "standard": False, 
            "function_list": extracted_features.get("function_list", ["N/A"]),
            "protocol_hint": extracted_features.get("protocol_hint", "None"),
            **extracted_features 
        }
        
        # Run the core analysis logic
        analysis_output = analyze_crypto_sample(input_sample, le, vocab_size, GLOBAL_MODELS)
        
        # Return the comprehensive result dictionary
        return analysis_output
        
    except json.JSONDecodeError:
        return {"status": "error", "message": "Input file is not a valid JSON format. Expecting structured feature JSON."}
    except Exception as e:
        # Return structured error for front-end
        return {"status": "error", "message": f"Analysis runtime error: {str(e)}"}