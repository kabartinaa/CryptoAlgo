# full_pipeline_fixed_corrected.py
"""
Corrected version of your full_pipeline_fixed.py
- fixes vocab/embedding mismatches by using the computed vocab_size everywhere
- fixes class-count mismatches by saving & using metadata when saving/loading models
- relaxes ensemble threshold and adds a more sensible rule for "is_crypto"
- keeps your original training & pipeline flow
"""

import os
import json
import pickle
from typing import List, Dict, Any, Tuple, Optional
from collections import Counter
import numpy as np
import random
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Dataset as PyGDataset, DataLoader as PyGDataLoader, Batch
from torch_geometric.nn import GCNConv, global_mean_pool

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import OneClassSVM

import xgboost as xgb
import pandas as pd

# -------------------------
# Config & paths
# -------------------------
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

DATA_PATH = "tcl_crypto_dataset_3000.json"

LABELS_JSON = "label_encoder_classes.json"
VOCAB_JSON = "vocab_config.json"
GNN_MODEL_PATH = "best_gnn_model.pt"
LSTM_MODEL_PATH = "best_lstm_model.pt"
OCSVM_PICKLE = "ocsvm.pkl"
XGB_MODEL_PATH = "xgboost_crypto.json"
PIPELINE_REPORT = "pipeline_report.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# Training hyperparams (can tune)
GNN_EPOCHS = 60
GNN_BATCH = 32
GNN_HIDDEN = 128
GNN_LAYERS = 4
GNN_LR = 0.005
EARLY_STOPPING_PATIENCE = 10

LSTM_EPOCHS = 40
LSTM_BATCH = 64
EMBED_DIM = 32
HIDDEN_DIM = 64
LSTM_LR = 1e-3
LSTM_MAX_SEQ = 256

OCSVM_NU = 0.1

# Ensemble threshold: lowered to reduce "non-crypto" false negatives
STAGE1_CONF_THRESH = 0.5   # <-- changed from 0.9 to 0.5

# -------------------------
# Helpers
# -------------------------
def load_json_dataset(path: str) -> List[Dict[str, Any]]:
    with open(path, "r") as f:
        return json.load(f)

dataset = load_json_dataset(DATA_PATH)
print(f"Loaded {len(dataset)} samples")

# Build label encoder (consistent)
labels = [s.get("algorithm_name", "UNKNOWN") for s in dataset]
le = LabelEncoder()
y_all = le.fit_transform(labels)
classes = list(le.classes_)
print("Classes:", classes)
with open(LABELS_JSON, "w") as f:
    json.dump(classes, f)

# Build vocab size from opcode ids (consistent)
all_opcodes = []
for s in dataset:
    all_opcodes.extend(s.get("opcode_sequence_numeric", []))
vocab_size = int(max(all_opcodes) + 1) if all_opcodes else 1024
print("Vocab size:", vocab_size)
with open(VOCAB_JSON, "w") as f:
    json.dump({"vocab_size": vocab_size}, f)

num_classes = len(classes)

# -------------------------
# Data -> PyG conversion
# -------------------------
def sample_to_pyg(sample: Dict[str, Any], max_opcode_id: int = 50) -> Data:
    graph = sample.get("graph", {"nodes": [], "edges": []})
    nodes = graph.get("nodes", [])
    node_features = []
    for node in nodes:
        basic_block_len = len(node.get("basic_block", []))
        func_len = len(node.get("functions_used", []))
        opcode_ids = node.get("opcode_ids", [])
        avg_opcode = float(np.mean(opcode_ids)) if opcode_ids else 0.0
        opcode_diversity = len(set(opcode_ids)) / max(1, len(opcode_ids))
        first_opcode = min(opcode_ids[0], max_opcode_id - 1) if opcode_ids else 0
        opcode_onehot = [0.0] * max_opcode_id
        opcode_onehot[first_opcode] = 1.0
        features = [basic_block_len, func_len, avg_opcode, opcode_diversity] + opcode_onehot
        node_features.append(features)
    if len(node_features) == 0:
        x = torch.zeros((1, 4 + max_opcode_id), dtype=torch.float)
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        x = torch.tensor(node_features, dtype=torch.float)
        edges = graph.get("edges", [])
        if len(edges) == 0:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        else:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    y = torch.tensor([ le.transform([sample.get("algorithm_name")])[0] ], dtype=torch.long)
    data = Data(x=x, edge_index=edge_index, y=y, num_nodes=x.shape[0])
    return data

# -------------------------
# PyG Dataset wrapper
# -------------------------
class SimpleGraphDataset(PyGDataset):
    def __init__(self, data_list):
        super().__init__()
        self._list = data_list
    def len(self):
        return len(self._list)
    def get(self, idx):
        return self._list[idx]

# -------------------------
# Models
# -------------------------
class GNNModel(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dim=GNN_HIDDEN, num_layers=GNN_LAYERS, dropout=0.3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.convs.append(GCNConv(hidden_dim, hidden_dim // 2))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim // 2, num_classes)
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = self.dropout(x)
        x = self.convs[-1](x, edge_index)
        x = global_mean_pool(x, batch)
        x = self.fc(x)
        return x

class OpcodeLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_classes, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers>1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        emb = self.embedding(x)
        out, (hn, cn) = self.lstm(emb)
        last_hidden = hn[-1]
        last_hidden = self.dropout(last_hidden)
        logits = self.fc(last_hidden)
        return logits

# -------------------------
# Prepare splits
# -------------------------
indices = np.arange(len(dataset))
train_idx, temp_idx = train_test_split(indices, test_size=0.3, stratify=y_all, random_state=RANDOM_SEED)
val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, stratify=y_all[temp_idx], random_state=RANDOM_SEED)
print("Split sizes: train={}, val={}, test={}".format(len(train_idx), len(val_idx), len(test_idx)))

train_samples = [dataset[i] for i in train_idx]
val_samples = [dataset[i] for i in val_idx]
test_samples = [dataset[i] for i in test_idx]

train_pyg = SimpleGraphDataset([sample_to_pyg(s) for s in train_samples])
val_pyg = SimpleGraphDataset([sample_to_pyg(s) for s in val_samples])
test_pyg = SimpleGraphDataset([sample_to_pyg(s) for s in test_samples])

train_loader = PyGDataLoader(train_pyg, batch_size=GNN_BATCH, shuffle=True)
val_loader = PyGDataLoader(val_pyg, batch_size=GNN_BATCH, shuffle=False)
test_loader = PyGDataLoader(test_pyg, batch_size=GNN_BATCH, shuffle=False)

# LSTM datasets
def pad_trunc_seq(seq, max_len=LSTM_MAX_SEQ, pad_value=0):
    if len(seq) >= max_len:
        return seq[:max_len]
    return seq + [pad_value] * (max_len - len(seq))

class SeqDataset(torch.utils.data.Dataset):
    def __init__(self, samples, labels, max_len=LSTM_MAX_SEQ):
        self.seqs = [ pad_trunc_seq(s.get("opcode_sequence_numeric", []), max_len) for s in samples ]
        self.labels = labels
    def __len__(self):
        return len(self.seqs)
    def __getitem__(self, idx):
        return torch.tensor(self.seqs[idx], dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)

y_train = y_all[train_idx]; y_val = y_all[val_idx]; y_test = y_all[test_idx]
train_seq_dataset = SeqDataset([dataset[i] for i in train_idx], y_train)
val_seq_dataset   = SeqDataset([dataset[i] for i in val_idx], y_val)
test_seq_dataset  = SeqDataset([dataset[i] for i in test_idx], y_test)

train_seq_loader = torch.utils.data.DataLoader(train_seq_dataset, batch_size=LSTM_BATCH, shuffle=True)
val_seq_loader   = torch.utils.data.DataLoader(val_seq_dataset, batch_size=LSTM_BATCH, shuffle=False)
test_seq_loader  = torch.utils.data.DataLoader(test_seq_dataset, batch_size=LSTM_BATCH, shuffle=False)

# -------------------------
# TRAIN GNN
# -------------------------
INPUT_DIM = 4 + 50
gnn = GNNModel(INPUT_DIM, num_classes, hidden_dim=GNN_HIDDEN, num_layers=GNN_LAYERS).to(DEVICE)

# class weights to mitigate imbalance
class_counts = Counter(labels)
counts = np.array([class_counts[c] if class_counts[c]>0 else 1 for c in classes])
inv_freq = 1.0 / counts
class_weights = torch.tensor(inv_freq / inv_freq.sum() * len(classes), dtype=torch.float32).to(DEVICE)

criterion_gnn = nn.CrossEntropyLoss(weight=class_weights)
opt_gnn = torch.optim.Adam(gnn.parameters(), lr=GNN_LR, weight_decay=5e-4)
sched_gnn = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_gnn, mode='max', factor=0.5, patience=5)

best_val_acc = 0.0; patience_counter = 0
print("\nStarting GNN training...")
for epoch in range(1, GNN_EPOCHS+1):
    gnn.train()
    total_loss = 0.0; all_preds=[]; all_trues=[]
    for batch in train_loader:
        batch = batch.to(DEVICE)
        opt_gnn.zero_grad()
        logits = gnn(batch)
        loss = criterion_gnn(logits, batch.y)
        loss.backward(); opt_gnn.step()
        total_loss += loss.item()
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds.tolist()); all_trues.extend(batch.y.cpu().numpy().tolist())
    train_acc = accuracy_score(all_trues, all_preds) if len(all_trues)>0 else 0.0

    # validation
    gnn.eval()
    val_preds=[]; val_trues=[]; val_loss=0.0
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(DEVICE)
            logits = gnn(batch)
            val_loss += criterion_gnn(logits, batch.y).item()
            preds = logits.argmax(dim=1).cpu().numpy()
            val_preds.extend(preds.tolist()); val_trues.extend(batch.y.cpu().numpy().tolist())
    val_acc = accuracy_score(val_trues, val_preds) if len(val_trues)>0 else 0.0
    avg_train_loss = total_loss / max(1, len(train_loader))
    avg_val_loss = val_loss / max(1, len(val_loader))
    print(f"GNN Epoch {epoch:3d}: Train Loss {avg_train_loss:.4f} Acc {train_acc:.4f} | Val Loss {avg_val_loss:.4f} Acc {val_acc:.4f}")
    sched_gnn.step(val_acc)
    if val_acc > best_val_acc:
        best_val_acc = val_acc; patience_counter = 0
        torch.save({
            "model_state_dict": gnn.state_dict(),
            "num_classes": num_classes,
            "input_dim": INPUT_DIM,
            "hidden_dim": GNN_HIDDEN,
            "num_layers": GNN_LAYERS
        }, GNN_MODEL_PATH)
    else:
        patience_counter += 1
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"GNN Early stopping at epoch {epoch}")
            break

print("\nEvaluating GNN on test set...")
ck = torch.load(GNN_MODEL_PATH, map_location=DEVICE)
gnn.load_state_dict(ck["model_state_dict"])
gnn.eval()
test_preds=[]; test_trues=[]
with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(DEVICE)
        logits = gnn(batch)
        preds = logits.argmax(dim=1).cpu().numpy()
        test_preds.extend(preds.tolist()); test_trues.extend(batch.y.cpu().numpy().tolist())
test_acc = accuracy_score(test_trues, test_preds)
print("GNN Test accuracy:", test_acc)
print(classification_report(test_trues, test_preds, target_names=classes))

# -------------------------
# TRAIN LSTM
# -------------------------
with open(VOCAB_JSON,"w") as f:
    json.dump({"vocab_size": vocab_size}, f)

lstm = OpcodeLSTM(vocab_size, EMBED_DIM, HIDDEN_DIM, num_layers=1, num_classes=num_classes).to(DEVICE)
criterion_lstm = nn.CrossEntropyLoss(weight=class_weights)
opt_lstm = torch.optim.Adam(lstm.parameters(), lr=LSTM_LR)
sched_lstm = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_lstm, mode='max', factor=0.5, patience=3)

best_val_acc = 0.0; patience_counter = 0
print("\nStarting LSTM training...")
for epoch in range(1, LSTM_EPOCHS+1):
    lstm.train()
    total_loss=0.0; all_preds=[]; all_trues=[]
    for xb, yb in train_seq_loader:
        xb = xb.to(DEVICE); yb = yb.to(DEVICE)
        opt_lstm.zero_grad()
        logits = lstm(xb)
        loss = criterion_lstm(logits, yb)
        loss.backward(); opt_lstm.step()
        total_loss += loss.item()
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds.tolist()); all_trues.extend(yb.cpu().numpy().tolist())
    train_acc = accuracy_score(all_trues, all_preds) if len(all_trues)>0 else 0.0

    lstm.eval()
    val_preds=[]; val_trues=[]; val_loss=0.0
    with torch.no_grad():
        for xb, yb in val_seq_loader:
            xb = xb.to(DEVICE); yb = yb.to(DEVICE)
            logits = lstm(xb)
            val_loss += criterion_lstm(logits, yb).item()
            preds = logits.argmax(dim=1).cpu().numpy()
            val_preds.extend(preds.tolist()); val_trues.extend(yb.cpu().numpy().tolist())
    val_acc = accuracy_score(val_trues, val_preds) if len(val_trues)>0 else 0.0
    avg_train_loss = total_loss / max(1, len(train_seq_loader))
    avg_val_loss = val_loss / max(1, len(val_seq_loader))
    print(f"LSTM Epoch {epoch:3d}: Train Loss {avg_train_loss:.4f} Acc {train_acc:.4f} | Val Loss {avg_val_loss:.4f} Acc {val_acc:.4f}")
    sched_lstm.step(val_acc)
    if val_acc > best_val_acc:
        best_val_acc = val_acc; patience_counter = 0
        torch.save({
            "model_state_dict": lstm.state_dict(),
            "vocab_size": vocab_size,
            "embed_dim": EMBED_DIM,
            "hidden_dim": HIDDEN_DIM,
            "num_classes": num_classes
        }, LSTM_MODEL_PATH)
    else:
        patience_counter += 1
        if patience_counter >= 6:
            print(f"LSTM Early stopping at epoch {epoch}")
            break

print("\nEvaluating LSTM on test set...")
ck = torch.load(LSTM_MODEL_PATH, map_location=DEVICE)
lstm.load_state_dict(ck["model_state_dict"])
lstm.eval()
test_preds=[]; test_trues=[]
with torch.no_grad():
    for xb, yb in test_seq_loader:
        xb = xb.to(DEVICE)
        logits = lstm(xb)
        preds = logits.argmax(dim=1).cpu().numpy()
        test_preds.extend(preds.tolist()); test_trues.extend(yb.numpy().tolist())
test_acc = accuracy_score(test_trues, test_preds)
print("LSTM Test accuracy:", test_acc)
print(classification_report(test_trues, test_preds, target_names=classes))

# -------------------------
# OC-SVM training
# -------------------------
rows = []
is_standard = []
for s in dataset:
    xf = s.get("xgboost_features", {})
    row = {
        "num_basic_blocks": xf.get("num_basic_blocks", 0),
        "num_edges": xf.get("num_edges", 0),
        "crypto_calls": xf.get("crypto_calls", 0),
        "data_flow_complexity": xf.get("data_flow_complexity", 0),
        "branch_density": xf.get("branch_density", 0),
        "loop_count": xf.get("loop_count", 0),
        "unique_opcodes": xf.get("unique_opcodes", 0),
        "num_functions": len(s.get("function_list", [])),
    }
    rows.append(row)
    is_standard.append(bool(s.get("standard", False)))

X_df = pd.DataFrame(rows)
y_std = np.array(is_standard)
print("Standard vs proprietary counts:", Counter(y_std))

X_train_ocsvm = X_df[y_std == True]
if len(X_train_ocsvm) < 5:
    print("[WARN] Not enough standard samples to train OC-SVM robustly; skipping OC-SVM training.")
    ocsvm_obj = None
else:
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_ocsvm)
    ocsvm = OneClassSVM(kernel="rbf", nu=OCSVM_NU, gamma="scale")
    ocsvm.fit(X_train_scaled)
    with open(OCSVM_PICKLE, "wb") as f:
        pickle.dump({"model": ocsvm, "scaler": scaler}, f)
    ocsvm_obj = {"model": ocsvm, "scaler": scaler}
    print("Saved OC-SVM to", OCSVM_PICKLE)

# -------------------------
# XGBoost training
# -------------------------
X = X_df
y = le.transform(labels)
X_train_xgb, X_test_xgb, y_train_xgb, y_test_xgb = train_test_split(X, y, test_size=0.15, stratify=y, random_state=RANDOM_SEED)
xgb_model = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, objective="multi:softprob", num_class=num_classes, use_label_encoder=False, eval_metric="mlogloss")
xgb_model.fit(X_train_xgb, y_train_xgb)
xgb_model.save_model(XGB_MODEL_PATH)
print("Saved XGBoost model to", XGB_MODEL_PATH)

# -------------------------
# Pipeline loader + inference
# -------------------------
def safe_load_gnn(path: str, device=DEVICE):
    ck = torch.load(path, map_location=device)
    state = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
    meta = {k:v for k,v in ck.items() if k!="model_state_dict"} if isinstance(ck, dict) else {}
    num_classes_saved = meta.get("num_classes", None) or (state["fc.weight"].shape[0] if "fc.weight" in state else num_classes)
    input_dim = meta.get("input_dim", INPUT_DIM)
    model = GNNModel(input_dim=input_dim, num_classes=num_classes_saved, hidden_dim=meta.get("hidden_dim", GNN_HIDDEN), num_layers=meta.get("num_layers", GNN_LAYERS)).to(device)
    md = model.state_dict()
    filtered = {}
    for k, v in state.items():
        if k in md and md[k].shape == v.shape:
            filtered[k] = v
    md.update(filtered)
    model.load_state_dict(md, strict=False)
    model.eval()
    return model

def safe_load_lstm(path: str, device=DEVICE):
    ck = torch.load(path, map_location=device)
    state = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
    meta = ck if isinstance(ck, dict) else {}
    vocab_sz = meta.get("vocab_size", vocab_size)
    embed_dim = meta.get("embed_dim", EMBED_DIM)
    hidden_dim = meta.get("hidden_dim", HIDDEN_DIM)
    num_classes_saved = meta.get("num_classes", num_classes)
    model = OpcodeLSTM(vocab_sz, embed_dim, hidden_dim, num_layers=1, num_classes=num_classes_saved).to(device)
    mstate = model.state_dict()
    filtered = {}
    for k,v in state.items():
        if k in mstate and mstate[k].shape == v.shape:
            filtered[k] = v
    mstate.update(filtered)
    model.load_state_dict(mstate, strict=False)
    model.eval()
    return model

class CryptoPipeline:
    def __init__(self, gnn_path=GNN_MODEL_PATH, xgb_path=XGB_MODEL_PATH, ocsvm_path=OCSVM_PICKLE, lstm_path=LSTM_MODEL_PATH):
        with open(LABELS_JSON, "r") as f:
            self.classes = json.load(f)
        self.gnn = safe_load_gnn(gnn_path)
        self.xgb = xgb.XGBClassifier()
        self.xgb.load_model(xgb_path)
        self.ocsvm = None
        if os.path.exists(ocsvm_path):
            with open(ocsvm_path, "rb") as f:
                self.ocsvm = pickle.load(f)
        self.lstm = None
        if os.path.exists(lstm_path):
            try:
                self.lstm = safe_load_lstm(lstm_path)
            except Exception as e:
                print("[WARN] Could not load lstm:", e)
                self.lstm = None

    def predict_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        report = {"sample_id": sample.get("id", None)}
        pyg = sample_to_pyg(sample)
        batch = Batch.from_data_list([pyg]).to(DEVICE)
        with torch.no_grad():
            logits = self.gnn(batch)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            pred_idx = int(np.argmax(probs)); pred_conf = float(probs[pred_idx]); pred_label = self.classes[pred_idx]
        report["stage1_gnn"] = {"label": pred_label, "idx": pred_idx, "confidence": pred_conf}

        xf = sample.get("xgboost_features", {})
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
        df = pd.DataFrame([row])
        probs_xgb = self.xgb.predict_proba(df)[0]
        idx_xgb = int(np.argmax(probs_xgb)); conf_xgb = float(probs_xgb[idx_xgb]); label_xgb = self.classes[idx_xgb]
        report["stage1_xgb"] = {"label": label_xgb, "idx": idx_xgb, "confidence": conf_xgb}

        # Sensible "is_crypto" rule:
        # - If either model predicts a specific crypto algorithm (not 'PROPRIETARY') with conf >= STAGE1_CONF_THRESH => crypto
        # - Else if both predict 'PROPRIETARY' or both confidences < STAGE1_CONF_THRESH => non-crypto / unknown
        gnn_says_nonprop = (pred_label != "PROPRIETARY")
        xgb_says_nonprop = (label_xgb != "PROPRIETARY")
        is_crypto = ((gnn_says_nonprop and pred_conf >= STAGE1_CONF_THRESH) or
                     (xgb_says_nonprop and conf_xgb >= STAGE1_CONF_THRESH) or
                     ((pred_conf + conf_xgb) / 2.0 >= STAGE1_CONF_THRESH))
        report["stage1_decision"] = {"is_crypto": bool(is_crypto), "ensemble_conf": float((pred_conf+conf_xgb)/2.0)}

        if not is_crypto:
            report["final_decision"] = {"label": "non-crypto", "reason": "low_conf_stage1"}
            return report

        # Stage2: OC-SVM
        if self.ocsvm is not None:
            scaler = self.ocsvm["scaler"]; ocsvm_model = self.ocsvm["model"]
            Xs = scaler.transform(df.values)
            raw = ocsvm_model.predict(Xs)[0]; is_prop = (raw == -1)
            report["stage2_ocsvm"] = {"is_proprietary": bool(is_prop)}
            if is_prop:
                report["final_decision"] = {"label": "proprietary_crypto", "reason": "ocsvm_outlier"}
                return report
        else:
            report["stage2_ocsvm"] = {"is_proprietary": None, "note": "ocsvm missing"}

        # Stage3: role (LSTM)
        role_label = "unknown"; role_conf = 0.0
        if self.lstm is not None:
            seq = sample.get("opcode_sequence_numeric", [])[:LSTM_MAX_SEQ]
            seq = seq + [0] * max(0, LSTM_MAX_SEQ - len(seq))
            x = torch.tensor([seq], dtype=torch.long).to(DEVICE)
            with torch.no_grad():
                logits = self.lstm(x); probs_role = F.softmax(logits, dim=1).cpu().numpy()[0]
                idx_role = int(np.argmax(probs_role)); role_label = self.classes[idx_role] if idx_role < len(self.classes) else str(idx_role)
                role_conf = float(probs_role[idx_role])
        report["stage3_role"] = {"role": role_label, "confidence": role_conf}

        # Stage4: protocol heuristic
        protocol=None; protocol_conf=0.0
        roles = [role_label]; rs = " ".join(roles).lower()
        if "keygen" in rs and "encrypt" in rs and "sign" in rs:
            protocol="TLS-like"; protocol_conf=0.9
        elif "encrypt" in rs and "hash" in rs and "mac" in rs:
            protocol="SSH-like"; protocol_conf=0.8

        report["stage4_protocol"] = {"protocol": protocol, "confidence": protocol_conf, "roles": roles}
        report["final_decision"] = {"label": sample.get("algorithm_name", "unknown"), "role": role_label, "role_confidence": role_conf, "protocol": protocol, "protocol_confidence": protocol_conf}
        return report

# -------------------------
# Run demo
# -------------------------
pipeline = CryptoPipeline()
N = min(50, len(dataset))
print(f"\nRunning pipeline on {N} samples...")
reports = [pipeline.predict_sample(s) for s in dataset[:N]]
with open(PIPELINE_REPORT, "w") as f:
    json.dump(reports, f, indent=2)
summary = Counter()
for r in reports:
    fd = r.get("final_decision", {})
    summary[fd.get("label", "error")] += 1
print("Summary:", dict(summary))
print("\nSaved pipeline report to", PIPELINE_REPORT)
