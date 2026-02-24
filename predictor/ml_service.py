from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

# === CONFIGURATION ===
MODEL_PATH = Path(__file__).parent.parent / "models" / "best_model_rung1_6.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === LOAD MODEL ===
print(f"Loading GNN model on {DEVICE}...")
import sys

sys.path.append(str(Path(__file__).parent))
from model import ExperimentalGNN

model = ExperimentalGNN(hidden_channels=512, num_layers=6, dropout_p=0.4)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
if 'model_state_dict' in checkpoint:
    model.load_state_dict(checkpoint['model_state_dict'])
else:
    model.load_state_dict(checkpoint)
model.to(DEVICE)
model.eval()
print("Model loaded successfully")

# === Pre processing the data ===
def create_edges(positions: np.ndarray, N: int) -> np.ndarray:
    """Creates a fully connected graph edges"""
    edges = []
    for i in range(N):
        for j in range(i + 1, N):
            edges.append([i, j])
    return np.array(edges, dtype=np.int64).T if edges else np.zeros((2, 0), dtype=np.int64)

def calculate_correlations_from_shots(
    bitstrings: np.ndarray, 
    edge_index: np.ndarray
) -> tuple:
    """
    Estimates Rydberg probabilities AND connected correlations from measurement shots.
    
    Args:
        bitstrings: np.ndarray of shape (num_shots, N) containing 0s and 1s
        edge_index: np.ndarray of shape (2, num_edges)
    
    Returns:
        rydberg_probs: np.ndarray of shape (N,)
        connected_corr: np.ndarray of shape (num_edges, 1)
    """
    num_shots, N = bitstrings.shape
    
    # 1. Calculate Marginal Probabilities P(i)
    rydberg_probs = np.mean(bitstrings, axis=0).astype(np.float32)
    
    # 2. Calculate Connected Correlations P(i,j) - P(i)P(j)
    num_edges = edge_index.shape[1]
    connected_corr = np.zeros((num_edges, 1), dtype=np.float32)
    
    for idx, (i, j) in enumerate(zip(edge_index[0], edge_index[1])):
        # Joint probability P(i,j): frequency where BOTH sites are excited
        joint_excitation = (bitstrings[:, i] == 1) & (bitstrings[:, j] == 1)
        p_ij = np.mean(joint_excitation)
        
        # Connected correlation
        connected_corr[idx] = p_ij - (rydberg_probs[i] * rydberg_probs[j])
    
    return rydberg_probs, connected_corr

def csv_to_graph(csv_path: str, subsystem_mask: str = None) -> Data:
    """
    Converts uploaded CSV -> PyG Data object.
    CSV format: each row is one measurement shot (e.g., 0,1,0,1...)
    """
    # 1. Load CSV (rows = shots, columns = sites)
    df = pd.read_csv(csv_path, header=None)
    bitstrings = df.values.astype(np.int64)  
    
    num_shots, N = bitstrings.shape
    Ny = N // 2  
    Nx = 2
    
    # 2. Generate Positions 
    positions = np.array([
        (col * 1.0, row * 2.0)  
        for row in range(Nx) 
        for col in range(Ny)
    ], dtype=np.float32)
    
    # 3. Compute Probabilities & Correlations 
    rydberg_probs, connected_corr = calculate_correlations_from_shots(
        bitstrings, 
        create_edges(positions, N)
    )
    
    # 4. Subsystem Mask
    if subsystem_mask is None:
        mask = np.array([1 if i < N//2 else 0 for i in range(N)], dtype=np.float32)
    else:
        mask = np.array([int(b) for b in subsystem_mask], dtype=np.float32)
    mask = mask.reshape(-1, 1)
    
    # 5. Node Features: [x, y, rydberg_prob, mask] 
    node_features = np.concatenate([
        positions,
        rydberg_probs.reshape(-1, 1),
        mask
    ], axis=1)
    

    edge_index = create_edges(positions, N)
    
    # 7. Edge Attributes: [angle, connected_corr, normalized_dist] 
    if edge_index.size > 0:
        pos_i = positions[edge_index[0]]
        pos_j = positions[edge_index[1]]
        vec_ij = pos_j - pos_i
        dist_ij = np.linalg.norm(vec_ij, axis=1, keepdims=True) / np.sqrt(N)
        angle_ij = np.arctan2(vec_ij[:, 1], vec_ij[:, 0]).reshape(-1, 1)
        
        edge_attr = np.concatenate([angle_ij, connected_corr, dist_ij], axis=1)
    else:
        edge_attr = np.zeros((0, 3), dtype=np.float32)
    
    # 8. Build Data Object 
    data = Data(
        x=torch.from_numpy(node_features).float(),
        edge_index=torch.from_numpy(edge_index).long(),
        edge_attr=torch.from_numpy(edge_attr).float(),
        system_size=torch.tensor([[N]], dtype=torch.float32),
        nA=torch.tensor([[mask.sum()]], dtype=torch.float32),
        nB=torch.tensor([[N - mask.sum()]], dtype=torch.float32)
    )
    
    return data

# === MAIN PREDICTION FUNCTION ===
def predict_entropy_from_csv(csv_path: str, subsystem_mask: str = None) -> dict:
    try:
        # 1. Preprocess
        graph_data = csv_to_graph(csv_path, subsystem_mask)
        graph_data = graph_data.to(DEVICE)
        
        # 2. Inference
        with torch.no_grad():
            prediction = model(graph_data)
        
        entropy_value = prediction.item()
        
        return {
            "success": True,
            "entropy": round(entropy_value, 4),
            "device": str(DEVICE),
            "system_size": int(graph_data.system_size.item())
        }
    except Exception as e:
        import traceback
        return {
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }