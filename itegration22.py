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
import subprocess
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
DATA_PATH = "tcl_crypto_dataset_3000.json" # Used only for initial setup of LE/Vocab

# --- GHIDRA CONFIGURATION (MUST BE CORRECTED FOR YOUR SYSTEM) ---
# UPDATE THESE PATHS!
GHIDRA_HOME = r"D:\block_cipher2\ghidra_11.4.3_PUBLIC" 
GHIDRA_RUNNER = os.path.join(GHIDRA_HOME, "support", "analyzeHeadless.bat") 
GHIDRA_PROJECT_DIR = r"D:\block_cipher2\GhidraProjectTemp" 
EXTRACTION_SCRIPT = r"D:\block_cipher2\ghidra_extractor.py"
OUTPUT_JSON_PATH = r"D:\block_cipher2\temp_features_output.json"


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
        # Renamed to fc_algo to match the saved checkpoint key
        self.fc_algo = nn.Linear(hidden_dim // 2, num_classes) 
        
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        for conv in self.convs[:-1]:
            x = conv(x, edge_index); x = F.relu(x); x = self.dropout(x)
        x = self.convs[-1](x, edge_index)
        x = global_mean_pool(x, batch)
        # Use the renamed layer
        x = self.fc_algo(x)
        return F.log_softmax(x, dim=-1)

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
        last_hidden = hn[-1]
        last_hidden = self.dropout(last_hidden)
        logits = self.fc(last_hidden)
        return logits

# --- Helper Functions for Data Preparation ---

def prepare_gnn_input(sample: Dict[str, Any], le: LabelEncoder) -> Data:
    """Converts a single sample dictionary into a PyTorch Geometric Data object."""
    graph = sample['graph']
    node_features = []
    
    # Handle empty graph gracefully
    if not graph.get('nodes'):
        return Data(x=torch.zeros((1, GNN_INPUT_DIM), dtype=torch.float), edge_index=torch.tensor([[]], dtype=torch.long), y=torch.tensor(0), num_nodes=1)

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
        node_features.append(features)
    
    x = torch.tensor(node_features, dtype=torch.float)
    
    # Handle potentially empty edge list
    edge_index_list = graph.get('edges', [])
    if edge_index_list:
        edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.tensor([[], []], dtype=torch.long)
        
    y_placeholder = torch.tensor(0, dtype=torch.long)
    
    return Data(x=x, edge_index=edge_index, y=y_placeholder, num_nodes=len(node_features))

def prepare_basic_features_input(sample: Dict[str, Any]) -> pd.DataFrame:
    """Converts a single sample's features into a Pandas DataFrame row for XGBoost/OCSVM."""
    xf = sample["xgboost_features"]
    row = {
        "num_basic_blocks": xf["num_basic_blocks"],
        "num_edges": xf["num_edges"],
        "crypto_calls": xf["crypto_calls"],
        "data_flow_complexity": xf["data_flow_complexity"],
        "branch_density": xf["branch_density"],
        "loop_count": xf["loop_count"],
        "unique_opcodes": xf["unique_opcodes"],
        "num_functions": len(sample.get("function_list", [])),
    }
    return pd.DataFrame([row])

def pad_sequence(sequence: List[int], max_len: int) -> torch.Tensor:
    """Pads or truncates opcode sequence for LSTM input."""
    if len(sequence) >= max_len:
        return torch.tensor(sequence[:max_len], dtype=torch.long).unsqueeze(0)
    else:
        padding_needed = max_len - len(sequence)
        padded_sequence = sequence + [0] * padding_needed # 0 is padding index
        return torch.tensor(padded_sequence, dtype=torch.long).unsqueeze(0)


# --- 3. Model Loading Function ---

def initialize_models(le: LabelEncoder, vocab_size: int) -> Dict[str, Any]:
    """Initializes and loads all models and the scaler."""
    models = {}
    num_classes = len(le.classes_)

    try:
        # Load OC-SVM Model and Scaler
        with open("ocsvm.pkl", "rb") as f:
            ocsvm_bundle = pickle.load(f)
        models["ocsvm_model"] = ocsvm_bundle["model"]
        models["ocsvm_scaler"] = ocsvm_bundle["scaler"]

        # Load GNN Model (with filtering fix for unexpected 'fc_arch' keys)
        gnn_model = GNNModel(GNN_INPUT_DIM, GNN_HIDDEN_DIM, num_classes, GNN_NUM_LAYERS).to(DEVICE)
        checkpoint = torch.load('best_gnn_model.pt', map_location=DEVICE)
        model_keys = set(gnn_model.state_dict().keys()) 
        filtered_checkpoint = {k: v for k, v in checkpoint.items() if k in model_keys}
        gnn_model.load_state_dict(filtered_checkpoint, strict=True)
        gnn_model.eval()
        models["gnn_model"] = gnn_model

        # Load LSTM Model (with fix to extract 'model_state_dict')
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

    except FileNotFoundError as e:
        raise Exception(f"Model file not found. Ensure all training files are present: {e}")
    except Exception as e:
        raise Exception(f"An error occurred during model loading: {e}")

    return models

# --- 4. Core Prediction Function ---

def analyze_crypto_sample(sample: Dict[str, Any], le: LabelEncoder, vocab_size: int, models: Dict[str, Any]) -> Dict[str, Any]:
    """
    Runs a single structured sample through all loaded models.
    """
    results = {}
    
    gnn_model = models["gnn_model"]
    lstm_model = models["lstm_model"]
    xgb_model = models["xgb_model"]
    ocsvm_model = models["ocsvm_model"]
    ocsvm_scaler = models["ocsvm_scaler"]

    # --- 1. GNN Prediction (Graph Structure) ---
    try:
        gnn_data = prepare_gnn_input(sample, le).to(DEVICE)
        gnn_batch = Batch.from_data_list([gnn_data])
        with torch.no_grad():
            output = gnn_model(gnn_batch)
            prediction = output.argmax(dim=1).item()
            results["GNN_Algo_Prediction"] = le.inverse_transform([prediction])[0]
    except Exception as e:
        results["GNN_Algo_Prediction"] = f"Error: {e}"

    # --- 2. LSTM Prediction (Opcode Sequence) ---
    try:
        opcode_sequence = sample.get("opcode_sequence_numeric", [])
        lstm_input = pad_sequence(opcode_sequence, MAX_SEQ_LEN).to(DEVICE)
        with torch.no_grad():
            output = lstm_model(lstm_input)
            prediction = output.argmax(dim=1).item()
            results["LSTM_Algo_Prediction"] = le.inverse_transform([prediction])[0]
    except Exception as e:
        results["LSTM_Algo_Prediction"] = f"Error: {e}"

    # --- 3. XGBoost & OC-SVM Predictions (Structural Features) ---
    try:
        # Prepare and scale features for both models
        X_df = prepare_basic_features_input(sample)
        X_scaled = ocsvm_scaler.transform(X_df)

        # XGBoost Prediction (Multiclass)
        xgb_prediction = xgb_model.predict(X_df)[0]
        results["XGBoost_Algo_Prediction"] = le.inverse_transform([xgb_prediction])[0]

        # OC-SVM Prediction (Standard/Proprietary)
        ocsvm_prediction = ocsvm_model.predict(X_scaled)[0]
        # +1 is Standard, -1 is Proprietary
        results["OCSVM_Standard_Detection"] = "Standard" if ocsvm_prediction == 1 else "Proprietary"
        
    except Exception as e:
        results["XGBoost_Algo_Prediction"] = f"Error: {e}"
        results["OCSVM_Standard_Detection"] = f"Error: {e}"
        
    # --- 4. Feature Insight (Non-model based) ---
    results["Protocol_Hint"] = sample.get("protocol_hint", "None")
    results["Functions_Detected"] = sample.get("function_list", ["None detected"])
    
    # Check for basic blockchain keywords (simple example)
    blockchain_keywords = ["secp256k1", "keccak", "SHA3", "RIPEMD"]
    is_blockchain = any(kw.lower() in str(sample).lower() for kw in blockchain_keywords)
    results["Blockchain_Related"] = "Likely" if is_blockchain else "Unlikely"

    # --- 5. Consensus ---
    algo_predictions = [
        p for k, p in results.items() if "Algo_Prediction" in k and not str(p).startswith("Error")
    ]
    if algo_predictions:
        algo_counts = Counter(algo_predictions)
        consensus_algo = algo_counts.most_common(1)[0][0]
        results["Final_Consensus_Algorithm"] = consensus_algo
    else:
        results["Final_Consensus_Algorithm"] = "NO CONSENSUS (All Models Failed)"

    return results


# --- 5. Feature Extraction via Ghidra (Implementation using subprocess) ---

def extract_features_from_binary(file_path: str) -> Dict[str, Any]:
    """
    Automates Ghidra in headless mode to extract features by executing the 
    ghidra_extractor.py script.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input file not found: {file_path}")
    
    if not os.path.exists(GHIDRA_PROJECT_DIR):
        os.makedirs(GHIDRA_PROJECT_DIR)

    # 1. Prepare Ghidra Command
    command = [
        GHIDRA_RUNNER,
        GHIDRA_PROJECT_DIR, 
        "-import", file_path,
        "-postscript", EXTRACTION_SCRIPT,
        # Pass input/output path to the Ghidra script via -scriptParam
        "-scriptParam", f"{file_path},{OUTPUT_JSON_PATH}", 
        "-deleteProject" 
    ]
    
    print(f"\n[Running Ghidra Static Analysis on {os.path.basename(file_path)}...]")
    
    try:
        # Run the command and wait for completion
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        # Uncomment the line below to see detailed Ghidra execution output for debugging
        # print(result.stdout) 

    except subprocess.CalledProcessError as e:
        print("FATAL: Ghidra execution failed. Check paths, project directory existence, and Java.")
        print(f"Stdout: {e.stdout}")
        print(f"Stderr: {e.stderr}")
        raise ValueError("Static analysis tool error during execution.")
    except FileNotFoundError:
        raise FileNotFoundError(f"Ghidra Runner not found. Check GHIDRA_RUNNER path: {GHIDRA_RUNNER}")

    # 2. Load the features from the intermediate JSON file
    if not os.path.exists(OUTPUT_JSON_PATH):
        raise FileNotFoundError("Ghidra script failed to produce the output JSON file. Check Ghidra log.")

    with open(OUTPUT_JSON_PATH, 'r') as f:
        extracted_data = json.load(f)
        
    os.remove(OUTPUT_JSON_PATH) 
    
    print(f"Feature extraction successful.")
    return extracted_data


# --- MAIN EXECUTION BLOCK ---

if __name__ == "__main__":
    
    # --- 1. Initial Setup: Load LE and Vocab Size ---
    try:
        with open(DATA_PATH, "r") as f:
            full_dataset = json.load(f)
    except FileNotFoundError:
        print(f"FATAL ERROR: Dataset file not found at {DATA_PATH}. Cannot initialize LabelEncoder/Vocab.")
        sys.exit(1)
    
    labels = [s["algorithm_name"] for s in full_dataset]
    le = LabelEncoder()
    le.fit(labels)
    
    all_ids = []; [all_ids.extend(s.get("opcode_sequence_numeric", [])) for s in full_dataset]
    vocab_size = max(all_ids) + 1 if all_ids else 1000 
    
    # --- 2. Accept Input File Path (Command Line Argument) ---
    if len(sys.argv) < 2:
        print("\nUsage: python integration2.py <path_to_input_file>")
        print("Example: python integration2.py ./my_new_sample.bin")
        sys.exit(1)
        
    input_file_path = sys.argv[1]
    
    # --- 3. Initialize Models ---
    try:
        models = initialize_models(le, vocab_size)
    except Exception as e:
        print(f"FATAL ERROR during model initialization: {e}")
        sys.exit(1)

    # --- 4. Process File, Extract Features, and Analyze ---
    try:
        # A. Feature Extraction (Runs Ghidra)
        extracted_features = extract_features_from_binary(input_file_path)
        
        # B. Assemble Sample Dictionary
        input_sample = {
            "id": os.path.basename(input_file_path),
            "algorithm_name": "UNKNOWN", 
            "standard": False, 
            "function_list": extracted_features.get("function_list", []),
            "protocol_hint": extracted_features.get("protocol_hint", "None"),
            **extracted_features # Merge extracted features (graph, opcode_sequence_numeric, xgboost_features)
        }
        
        # C. Run Analysis
        analysis_output = analyze_crypto_sample(input_sample, le, vocab_size, models)
        
    except Exception as e:
        print(f"\nFATAL RUNTIME ERROR during analysis of {input_file_path}: {e}")
        sys.exit(1)

    # --- 5. Display Final Report ---
    
    print(f"\n--- 🔬 Analysis Report for: {input_sample['id']} ---")
    
    print("\n## 📄 Extracted Features (Input to Models)")
    print("------------------------------------------")
    # Print the graph and sequence data (trimmed for brevity)
    print(f"XGBoost Features: {input_sample.get('xgboost_features', 'N/A')}")
    print(f"Graph Nodes: {len(input_sample.get('graph', {}).get('nodes', []))}")
    print(f"Opcode Sequence Length: {len(input_sample.get('opcode_sequence_numeric', []))}")
    print("------------------------------------------")
    
    print("\n## ✅ Model Predictions & Summary")
    print("------------------------------------------")
    
    print(f"**Final Consensus Algorithm:** {analysis_output.get('Final_Consensus_Algorithm', 'N/A')}")
    print(f"**Implementation Type:**     {analysis_output.get('OCSVM_Standard_Detection', 'N/A')}")
    
    print("\n### Model Breakdown (Algorithm Classification)")
    print(f"GNN (Graph) Prediction   : {analysis_output['GNN_Algo_Prediction']}")
    print(f"LSTM (Opcode) Prediction : {analysis_output['LSTM_Algo_Prediction']}")
    print(f"XGB (Structural) Prediction: {analysis_output['XGBoost_Algo_Prediction']}")
    
    print("\n### Feature Insights")
    print(f"Protocol Hint            : {analysis_output['Protocol_Hint']}")
    print(f"Functions Detected       : {analysis_output['Functions_Detected']}")
    print(f"Blockchain Related       : {analysis_output['Blockchain_Related']}")
    
    print("------------------------------------------")
    print("Analysis Complete.")