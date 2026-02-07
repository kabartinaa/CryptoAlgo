# --- GHIDRA CONFIGURATION (MUST BE CORRECTED FOR YOUR SYSTEM) ---
# YOU MUST UPDATE THESE PATHS!
import os
GHIDRA_HOME = r"D:\block_cipher2\ghidra_11.4.3_PUBLIC" 
GHIDRA_RUNNER = os.path.join(GHIDRA_HOME, "support", "analyzeHeadless.bat") 
GHIDRA_PROJECT_DIR = r"D:\block_cipher2\GhidraProjectTemp" 
EXTRACTION_SCRIPT = r"D:\block_cipher2\ghidra_extractor.py" 
OUTPUT_JSON_PATH = r"D:\block_cipher2\temp_features_output.json"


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
import subprocess # Reintroduced for Ghidra execution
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
NUM_LAYERS = 1          
MAX_OPCODE_ID = 50      
MAX_SEQ_LEN = 256       
DATA_PATH = "tcl_crypto_dataset_3000.json" 

# --- GHIDRA CONFIGURATION (MUST BE CORRECTED FOR YOUR SYSTEM) ---
# !!! UPDATE THESE PATHS !!!
GHIDRA_HOME = r"D:\block_cipher2\ghidra_11.4.3_PUBLIC" 
GHIDRA_RUNNER = os.path.join(GHIDRA_HOME, "support", "analyzeHeadless.bat") 
GHIDRA_PROJECT_DIR = r"D:\block_cipher2\GhidraProjectTemp" 
EXTRACTION_SCRIPT = r"D:\block_cipher2\ghidra_extractor.py" 
OUTPUT_JSON_PATH = r"D:\block_cipher2\temp_features_output.json"

# --- 1. GNN Model Class (Unchanged) ---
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
            intermediate_output.append(x.mean().item()) 
            
        x = self.convs[-1](x, edge_index)
        x_pooled = global_mean_pool(x, batch)
        
        logits = self.fc_algo(x_pooled)
        return (intermediate_output, F.log_softmax(logits, dim=-1))

# --- 2. LSTM Model Class (Unchanged) ---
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
        return (last_hidden.mean().item(), logits)

# --- Helper Functions for Data Preparation (Unchanged) ---
def prepare_gnn_input(sample: Dict[str, Any], le: LabelEncoder) -> Data:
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
    xf = sample.get("xgboost_features", {})
    if not xf:
        raise ValueError("Missing 'xgboost_features' in input data.")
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
    if len(sequence) >= max_len:
        return torch.tensor(sequence[:max_len], dtype=torch.long).unsqueeze(0)
    else:
        padding_needed = max_len - len(sequence)
        padded_sequence = sequence + [0] * padding_needed 
        return torch.tensor(padded_sequence, dtype=torch.long).unsqueeze(0)

# --- 3. Model Loading Function (Unchanged) ---
def initialize_models(le: LabelEncoder, vocab_size: int) -> Dict[str, Any]:
    models = {}
    num_classes = len(le.classes_)
    try:
        with open("ocsvm.pkl", "rb") as f:
            ocsvm_bundle = pickle.load(f)
        models["ocsvm_model"] = ocsvm_bundle["model"]
        models["ocsvm_scaler"] = ocsvm_bundle["scaler"]
        gnn_model = GNNModel(GNN_INPUT_DIM, GNN_HIDDEN_DIM, num_classes, GNN_NUM_LAYERS).to(DEVICE)
        checkpoint = torch.load('best_gnn_model.pt', map_location=DEVICE)
        model_keys = set(gnn_model.state_dict().keys()) 
        filtered_checkpoint = {k: v for k, v in checkpoint.items() if k in model_keys}
        gnn_model.load_state_dict(filtered_checkpoint, strict=True)
        gnn_model.eval()
        models["gnn_model"] = gnn_model
        lstm_model = OpcodeLSTM(vocab_size, LSTM_EMBED_DIM, LSTM_HIDDEN_DIM, NUM_LAYERS, num_classes).to(DEVICE)
        lstm_checkpoint = torch.load('best_lstm_model.pt', map_location=DEVICE)
        lstm_state_dict = lstm_checkpoint.get('model_state_dict', lstm_checkpoint) 
        lstm_model.load_state_dict(lstm_state_dict)
        lstm_model.eval()
        models["lstm_model"] = lstm_model
        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model("xgboost_crypto.json")
        models["xgb_model"] = xgb_model
        print("All four models (GNN, LSTM, XGBoost, OC-SVM) loaded successfully.")
    except FileNotFoundError as e:
        raise Exception(f"Model or required file not found. Ensure all files are present: {e}")
    except Exception as e:
        raise Exception(f"An error occurred during model loading: {e}")
    return models

# --- 4. Core Prediction Function (Unchanged logic) ---
def analyze_crypto_sample(sample: Dict[str, Any], le: LabelEncoder, vocab_size: int, models: Dict[str, Any]) -> Dict[str, Any]:
    results = {}
    gnn_model = models["gnn_model"]
    lstm_model = models["lstm_model"]
    xgb_model = models["xgb_model"]
    ocsvm_model = models["ocsvm_model"]
    ocsvm_scaler = models["ocsvm_scaler"]
    results["TRACE"] = {}

    # 1. GNN Prediction 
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
        results["GNN_Algo_Prediction"] = f"Error: {e}"
        results["TRACE"]["GNN"] = {"Error": str(e)}

    # 2. LSTM Prediction 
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
        results["LSTM_Algo_Prediction"] = f"Error: {e}"
        results["TRACE"]["LSTM"] = {"Error": str(e)}

    # 3. XGBoost & OC-SVM Predictions 
    try:
        X_df = prepare_basic_features_input(sample)
        X_features = X_df.values[0] 
        X_scaled = ocsvm_scaler.transform(X_df)
        xgb_prediction_idx = xgb_model.predict(X_df)[0]
        xgb_prediction_proba = xgb_model.predict_proba(X_df)[0]
        xgb_prediction_algo = le.inverse_transform([xgb_prediction_idx])[0]
        results["XGBoost_Algo_Prediction"] = xgb_prediction_algo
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
        }
    except Exception as e:
        results["XGBoost_Algo_Prediction"] = f"Error: {e}"
        results["OCSVM_Standard_Detection"] = f"Error: {e}"
        results["TRACE"]["XGBoost/OCSVM"] = {"Error": str(e)}

    # 4. Consensus 
    algo_predictions = [p for k, p in results.items() if "Algo_Prediction" in k and not str(p).startswith("Error")]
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
    
    # 5. Feature Insight
    results["Protocol_Hint"] = sample.get("protocol_hint", "None")
    results["Functions_Detected"] = sample.get("function_list", ["None detected"])
    blockchain_keywords = ["secp256k1", "keccak", "SHA3", "RIPEMD"]
    is_blockchain = any(kw.lower() in str(sample).lower() for kw in blockchain_keywords)
    results["Blockchain_Related"] = "Likely" if is_blockchain else "Unlikely"

    return results

# --- New/Reintroduced Feature Extraction Functions ---

def load_features_from_json(file_path: str) -> Dict[str, Any]:
    """Loads features from a pre-extracted JSON file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input JSON file not found: {file_path}")
    print(f"\n[Loading features from {os.path.basename(file_path)} (JSON input)]...")
    with open(file_path, 'r') as f:
        return json.load(f)

def extract_features_from_binary(file_path: str) -> Dict[str, Any]:
    """Automates Ghidra in headless mode to extract features."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input binary file not found: {file_path}")
    if not os.path.exists(GHIDRA_PROJECT_DIR):
        os.makedirs(GHIDRA_PROJECT_DIR)

    command = [
        GHIDRA_RUNNER,
        GHIDRA_PROJECT_DIR, 
        "-import", file_path,
        "-postscript", EXTRACTION_SCRIPT,
        "-scriptParam", f"{file_path},{OUTPUT_JSON_PATH}", 
        "-deleteProject" 
    ]
    
    print(f"\n[Running Ghidra Static Analysis on {os.path.basename(file_path)} (Binary input)...]")
    
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print("FATAL: Ghidra execution failed. Check paths, Ghidra log, and Java setup.")
        print(f"Stderr: {e.stderr}")
        raise ValueError("Static analysis tool error during execution.")
    except FileNotFoundError:
        raise FileNotFoundError(f"Ghidra Runner not found. Check GHIDRA_RUNNER path: {GHIDRA_RUNNER}")

    if not os.path.exists(OUTPUT_JSON_PATH):
        raise FileNotFoundError("Ghidra script failed to produce the output JSON file. Check Ghidra log.")

    with open(OUTPUT_JSON_PATH, 'r') as f:
        extracted_data = json.load(f)
        
    os.remove(OUTPUT_JSON_PATH) 
    print(f"Feature extraction successful.")
    return extracted_data


# --- MAIN EXECUTION BLOCK (Now handles both BINARY and JSON inputs) ---

if __name__ == "__main__":
    
    # --- 1. Initial Setup: Load LE and Vocab Size ---
    try:
        with open(DATA_PATH, "r") as f:
            full_dataset = json.load(f)
    except FileNotFoundError:
        print(f"FATAL ERROR: Dataset file not found at {DATA_PATH}. Cannot initialize LabelEncoder.")
        sys.exit(1)
    
    labels = [s["algorithm_name"] for s in full_dataset]
    le = LabelEncoder()
    le.fit(labels)
    all_ids = []; [all_ids.extend(s.get("opcode_sequence_numeric", [])) for s in full_dataset]
    vocab_size = max(all_ids) + 1 if all_ids else 1000 
    
    # --- 2. Accept Input File Path ---
    if len(sys.argv) < 2:
        print("\nUsage: python crypto_analysis_integrated.py <path_to_input_file>")
        print("Input can be a binary file (e.g., .bin, .exe) or a feature JSON file.")
        sys.exit(1)
        
    input_file_path = sys.argv[1]
    
    # --- 3. Initialize Models ---
    try:
        models = initialize_models(le, vocab_size)
    except Exception as e:
        print(f"FATAL ERROR during model initialization: {e}")
        sys.exit(1)

    # --- 4. Process File: Determine Type and Extract Features ---
    file_extension = os.path.splitext(input_file_path)[1].lower()
    
    try:
        if file_extension == ".json":
            # Input is a pre-extracted JSON file
            extracted_features = load_features_from_json(input_file_path)
            input_source = "JSON Feature File"
        else:
            # Input is assumed to be a binary file, requires Ghidra extraction
            extracted_features = extract_features_from_binary(input_file_path)
            input_source = "Binary File (via Ghidra)"
            
        # Assemble Sample Dictionary
        input_sample = {
            "id": os.path.basename(input_file_path),
            "algorithm_name": "UNKNOWN", 
            "function_list": extracted_features.get("function_list", ["N/A"]),
            "protocol_hint": extracted_features.get("protocol_hint", "None"),
            **extracted_features 
        }
        
        # Run Analysis
        analysis_output = analyze_crypto_sample(input_sample, le, vocab_size, models)
        
    except Exception as e:
        print(f"\nFATAL RUNTIME ERROR during analysis of {input_file_path}: {e}")
        sys.exit(1)

    # --- 5. Display Final Report ---
    
    print(f"\n--- 🔬 Analysis Report for: {input_sample['id']} ---")
    print(f"Input Source: {input_source}")
    
    print("\n## 🎯 Final Classification")
    print("------------------------------------------")
    
    consensus_algo = analysis_output.get('Final_Consensus_Algorithm', 'N/A')
    consensus_count = analysis_output.get('Consensus_Majority_Count', 0)
    print(f"**Final Consensus Algorithm:** {consensus_algo} (Voted by {consensus_count} models)")
    print(f"**Implementation Type (OCSVM):** {analysis_output.get('OCSVM_Standard_Detection', 'N/A')}")
    
    print("\n### Model Breakdown (Algorithm Classification)")
    print(f"GNN (Graph Structure)    : {analysis_output['GNN_Algo_Prediction']}")
    print(f"LSTM (Opcode Sequence)   : {analysis_output['LSTM_Algo_Prediction']}")
    print(f"XGB (Structural Features): {analysis_output['XGBoost_Algo_Prediction']}")

    # --- 6. Detailed Traceability (The "Blockchain") ---
    print("\n## ⛓️ Blockchain of Prediction (Step-by-Step Trace)")
    print("------------------------------------------")
    
    # GNN Trace
    gnn_trace = analysis_output["TRACE"].get("GNN", {})
    if not gnn_trace.get("Error"):
        print(f"\n### 1. GNN Model Trace (Focus: Control Flow Graph & Node Features)")
        print(f"* Input Feature Matrix Shape: {gnn_trace.get('Input_Shape')}")
        for step in gnn_trace.get('Processing_Steps', []):
            print(f"  - {step}")
        print(f"* Final Output Logits Mean: {gnn_trace.get('Final_Logits_Mean'):.4f}")
        print(f"**GNN Prediction:** {gnn_trace.get('Predicted_Algorithm')}")
    else:
        print(f"### 1. GNN Model Trace: ERROR ({gnn_trace.get('Error')})")

    # LSTM Trace
    lstm_trace = analysis_output["TRACE"].get("LSTM", {})
    if not lstm_trace.get("Error"):
        print(f"\n### 2. LSTM Model Trace (Focus: Opcode Sequence)")
        print(f"* Input Opcode Sequence Length: {lstm_trace.get('Input_Sequence_Length')}")
        for step in lstm_trace.get('Processing_Steps', []):
            print(f"  - {step}")
        print(f"* Final Output Logits Mean: {lstm_trace.get('Final_Logits_Mean'):.4f}")
        print(f"**LSTM Prediction:** {lstm_trace.get('Predicted_Algorithm')}")
    else:
        print(f"### 2. LSTM Model Trace: ERROR ({lstm_trace.get('Error')})")

    # XGBoost / OCSVM Trace
    xgb_ocsvm_trace = analysis_output["TRACE"].get("XGBoost/OCSVM", {})
    if not xgb_ocsvm_trace.get("Error"):
        print(f"\n### 3. Structural Models Trace (Focus: Feature Vector)")
        print(f"* Input Feature Vector (8 values): {xgb_ocsvm_trace.get('Input_Features')}")
        for step in xgb_ocsvm_trace.get('Processing_Steps', []):
            print(f"  - {step}")
        print(f"**XGBoost Prediction:** {xgb_ocsvm_trace.get('XGBoost_Predicted_Algorithm')}")
        print(f"**OCSVM Prediction:** {xgb_ocsvm_trace.get('OCSVM_Predicted_Type')}")
    else:
        print(f"### 3. Structural Models Trace: ERROR ({xgb_ocsvm_trace.get('Error')})")

    # Consensus Trace
    consensus_trace = analysis_output["TRACE"].get("Consensus", {})
    print(f"\n### 4. Consensus Decision")
    print(f"* Voters: {consensus_trace.get('Voters', [])}")
    print(f"* Final Decision: {consensus_trace.get('Final_Decision', 'N/A')}")
    
    
    print("\n--- Feature Insights ---")
    print(f"Protocol Hint            : {analysis_output['Protocol_Hint']}")
    func_list = analysis_output.get('Functions_Detected', [])
    print(f"Functions Detected       : {', '.join(func_list) if isinstance(func_list, list) else func_list}")
    print(f"Blockchain Related       : {analysis_output['Blockchain_Related']}")
    
    print("------------------------------------------")
    print("Analysis Complete.")