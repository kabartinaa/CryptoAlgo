import streamlit as st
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
import io
from sklearn.preprocessing import LabelEncoder
from collections import Counter
from typing import Dict, Any, List, Optional
import os

# Set page config
st.set_page_config(
    page_title="🔐 Crypto Algorithm Classifier",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .trace-section {
        background-color: #e8f4f8;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #ff7f0e;
    }
    .error-box {
        background-color: #ffe6e6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #d62728;
    }
</style>
""", unsafe_allow_html=True)

# Set device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- CONFIG & CONSTANTS ---
GNN_INPUT_DIM = 54
GNN_HIDDEN_DIM = 128
GNN_NUM_LAYERS = 4
LSTM_EMBED_DIM = 32
LSTM_HIDDEN_DIM = 64
NUM_LAYERS = 1
MAX_OPCODE_ID = 50
MAX_SEQ_LEN = 256
DATA_PATH = "tcl_crypto_dataset_3000.json"

# --- Model Classes (Same as original) ---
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

# --- Helper Functions (Same as original, slightly modified for Streamlit) ---
@st.cache_data
def load_label_encoder_and_vocab():
    """Load LabelEncoder and vocab size from dataset."""
    try:
        with open(DATA_PATH, "r") as f:
            full_dataset = json.load(f)
        labels = [s["algorithm_name"] for s in full_dataset]
        le = LabelEncoder()
        le.fit(labels)
        
        all_ids = []
        [all_ids.extend(s.get("opcode_sequence_numeric", [])) for s in full_dataset]
        vocab_size = max(all_ids) + 1 if all_ids else 1000
        
        return le, vocab_size
    except FileNotFoundError:
        st.error(f"Dataset file not found: {DATA_PATH}")
        return None, None

@st.cache_resource
def initialize_models(le, vocab_size):
    """Initialize and load all models."""
    if le is None or vocab_size is None:
        return None
        
    models = {}
    num_classes = len(le.classes_)

    try:
        # Load OC-SVM
        with open("ocsvm.pkl", "rb") as f:
            ocsvm_bundle = pickle.load(f)
        models["ocsvm_model"] = ocsvm_bundle["model"]
        models["ocsvm_scaler"] = ocsvm_bundle["scaler"]

        # Load GNN
        gnn_model = GNNModel(GNN_INPUT_DIM, GNN_HIDDEN_DIM, num_classes, GNN_NUM_LAYERS).to(DEVICE)
        checkpoint = torch.load('best_gnn_model.pt', map_location=DEVICE)
        model_keys = set(gnn_model.state_dict().keys())
        filtered_checkpoint = {k: v for k, v in checkpoint.items() if k in model_keys}
        gnn_model.load_state_dict(filtered_checkpoint, strict=True)
        gnn_model.eval()
        models["gnn_model"] = gnn_model

        # Load LSTM
        lstm_model = OpcodeLSTM(vocab_size, LSTM_EMBED_DIM, LSTM_HIDDEN_DIM, NUM_LAYERS, num_classes).to(DEVICE)
        lstm_checkpoint = torch.load('best_lstm_model.pt', map_location=DEVICE)
        lstm_state_dict = lstm_checkpoint.get('model_state_dict', lstm_checkpoint)
        lstm_model.load_state_dict(lstm_state_dict)
        lstm_model.eval()
        models["lstm_model"] = lstm_model

        # Load XGBoost
        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model("xgboost_crypto.json")
        models["xgb_model"] = xgb_model
        
        return models
    except Exception as e:
        st.error(f"Model loading error: {e}")
        return None

# Include all the helper functions (prepare_gnn_input, prepare_basic_features_input, etc.)
# ... (Copy all helper functions from your original code here - prepare_gnn_input, prepare_basic_features_input, pad_sequence, analyze_crypto_sample, load_features_from_json)

def prepare_gnn_input(sample: Dict[str, Any], le: LabelEncoder) -> Data:
    """Converts a single sample dictionary into a PyTorch Geometric Data object."""
    graph = sample.get('graph', {})
    node_features = []
    
    if not graph.get('nodes'):
        return Data(x=torch.zeros((1, GNN_INPUT_DIM), dtype=torch.float), 
                   edge_index=torch.tensor([[], []], dtype=torch.long), 
                   y=torch.tensor(0), num_nodes=1)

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
    """Pads or truncates opcode sequence for LSTM input."""
    if len(sequence) >= max_len:
        return torch.tensor(sequence[:max_len], dtype=torch.long).unsqueeze(0)
    else:
        padding_needed = max_len - len(sequence)
        padded_sequence = sequence + [0] * padding_needed 
        return torch.tensor(padded_sequence, dtype=torch.long).unsqueeze(0)

def analyze_crypto_sample(sample: Dict[str, Any], le: LabelEncoder, vocab_size: int, models: Dict[str, Any]) -> Dict[str, Any]:
    """Core prediction function - same as original."""
    # ... (Copy the entire analyze_crypto_sample function from your original code)
    # For brevity, I'll note that this function needs to be copied exactly as in your original code
    pass  # Replace with full function

# --- Streamlit App ---
def main():
    st.markdown('<h1 class="main-header">🔐 Crypto Algorithm Classifier</h1>', unsafe_allow_html=True)
    st.markdown("Upload your feature JSON file to analyze cryptographic implementations with 4-model ensemble (GNN + LSTM + XGBoost + OC-SVM)")
    
    # Sidebar for file upload and status
    st.sidebar.header("📁 Input")
    uploaded_file = st.sidebar.file_uploader(
        "Choose a feature JSON file", 
        type="json",
        help="Upload JSON file containing: graph, opcode_sequence_numeric, xgboost_features"
    )
    
    # Initialize models
    if 'le' not in st.session_state:
        with st.spinner("Loading LabelEncoder and vocabulary..."):
            st.session_state.le, st.session_state.vocab_size = load_label_encoder_and_vocab()
    
    if 'models' not in st.session_state and st.session_state.le is not None:
        with st.spinner("Loading models (GNN, LSTM, XGBoost, OC-SVM)... This may take a moment."):
            st.session_state.models = initialize_models(st.session_state.le, st.session_state.vocab_size)
    
    # Main content
    if uploaded_file is not None and st.session_state.models is not None:
        try:
            # Load and parse JSON
            json_data = json.load(uploaded_file)
            
            # Prepare sample
            input_sample = {
                "id": uploaded_file.name,
                "algorithm_name": "UNKNOWN", 
                "standard": False, 
                "function_list": json_data.get("function_list", ["N/A"]),
                "protocol_hint": json_data.get("protocol_hint", "None"),
                **json_data 
            }
            
            with st.spinner("🔬 Running multi-model analysis..."):
                analysis_output = analyze_crypto_sample(
                    input_sample, 
                    st.session_state.le, 
                    st.session_state.vocab_size, 
                    st.session_state.models
                )
            
            # Display Results
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 🎯 Final Classification")
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                consensus_algo = analysis_output.get('Final_Consensus_Algorithm', 'N/A')
                consensus_count = analysis_output.get('Consensus_Majority_Count', 0)
                st.metric(
                    label="**Consensus Algorithm**", 
                    value=consensus_algo,
                    delta=f"{consensus_count}/3 models"
                )
                st.metric(
                    label="**Implementation Type**", 
                    value=analysis_output.get('OCSVM_Standard_Detection', 'N/A')
                )
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown("### 📊 Model Votes")
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("GNN", analysis_output.get('GNN_Algo_Prediction', 'N/A'))
                with col_b:
                    st.metric("LSTM", analysis_output.get('LSTM_Algo_Prediction', 'N/A'))
                with col_c:
                    st.metric("XGBoost", analysis_output.get('XGBoost_Algo_Prediction', 'N/A'))
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Detailed Trace
            st.markdown("## ⛓️ Prediction Traceability")
            
            trace_data = analysis_output.get("TRACE", {})
            
            # GNN Trace
            with st.expander("1️⃣ GNN (Graph Structure)", expanded=True):
                gnn_trace = trace_data.get("GNN", {})
                if "Error" not in gnn_trace:
                    st.json({
                        "Input Shape": gnn_trace.get('Input_Shape'),
                        "Conv Layers": gnn_trace.get('Processing_Steps', []),
                        "Final Logits": f"{gnn_trace.get('Final_Logits_Mean'):.4f}",
                        "Prediction": gnn_trace.get('Predicted_Algorithm')
                    })
                else:
                    st.error(f"GNN Error: {gnn_trace.get('Error')}")
            
            # LSTM Trace
            with st.expander("2️⃣ LSTM (Opcode Sequence)", expanded=True):
                lstm_trace = trace_data.get("LSTM", {})
                if "Error" not in lstm_trace:
                    st.json({
                        "Sequence Length": lstm_trace.get('Input_Sequence_Length'),
                        "Processing Steps": lstm_trace.get('Processing_Steps', []),
                        "Final Logits": f"{lstm_trace.get('Final_Logits_Mean'):.4f}",
                        "Prediction": lstm_trace.get('Predicted_Algorithm')
                    })
                else:
                    st.error(f"LSTM Error: {lstm_trace.get('Error')}")
            
            # XGBoost/OCSVM Trace
            with st.expander("3️⃣ XGBoost + OC-SVM (Features)", expanded=True):
                xgb_trace = trace_data.get("XGBoost/OCSVM", {})
                if "Error" not in xgb_trace:
                    st.json({
                        "Input Features": xgb_trace.get('Input_Features'),
                        "Processing Steps": xgb_trace.get('Processing_Steps', []),
                        "XGBoost Prediction": xgb_trace.get('XGBoost_Predicted_Algorithm'),
                        "OC-SVM Type": xgb_trace.get('OCSVM_Predicted_Type')
                    })
                else:
                    st.error(f"XGBoost/OCSVM Error: {xgb_trace.get('Error')}")
            
            # Consensus
            with st.expander("4️⃣ Consensus Decision"):
                consensus_trace = trace_data.get("Consensus", {})
                st.json({
                    "Voters": consensus_trace.get('Voters', []),
                    "Decision": consensus_trace.get('Final_Decision', 'N/A')
                })
            
            # Feature Insights
            st.markdown("### 🔍 Feature Insights")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.info(f"**Protocol**: {analysis_output.get('Protocol_Hint', 'None')}")
            with col2:
                funcs = analysis_output.get('Functions_Detected', [])
                st.success(f"**Functions**: {', '.join(funcs) if isinstance(funcs, list) else funcs}")
            
            # Download results
            json_str = json.dumps(analysis_output, indent=2)
            st.download_button(
                label="📥 Download Analysis Report",
                data=json_str,
                file_name=f"{uploaded_file.name}_analysis.json",
                mime="application/json"
            )
            
        except Exception as e:
            st.error(f"Analysis failed: {str(e)}")
            st.exception(e)
    
    elif uploaded_file is None:
        st.info("👆 Please upload a feature JSON file in the sidebar")
    
    elif st.session_state.models is None:
        st.warning("⚠️ Models failed to load. Check if all model files are present.")
    
    # Footer
    st.markdown("---")
    st.markdown("*Multi-model cryptographic algorithm classifier with full prediction traceability*")

if __name__ == "__main__":
    main()
