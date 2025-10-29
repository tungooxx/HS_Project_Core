import cv2
import numpy as np
import os
from matplotlib import pyplot as plt
import time
import math
import torch

from sklearn.model_selection import train_test_split
# from tensorflow.keras.utils import to_categorical
DATA_PATH = os.path.join('Rework_Data')
actions = np.array(["Xin chao","Tu Choi","Le Halloween","Ruc Ro","May Man","Xin loi",
                    "Dia Chi","San Truong","Thay","Toi","Nhan Vien","Khong quen","Nghi Hoc",
                    "Tiep tan","Ngay nay","Cam on","Ky nang","Hap dan","Thuong Xuyen", "Cam Trai",
                    "Kha Nang", "Di Dao"])
# actions = np.array(["Xin Chao","Tu Choi", "May Man", "Thay", "Le Halloween","Ruc Ro", "Xin Loi",
#                     "Dia Chi","San Truong", "Toi"])
no_sequences = 50

# Frame
sequence_length = 40

label_map = {label:num for num, label in enumerate(actions)}

sequences, labels = [], []
for action in actions:
    for sequence in range(no_sequences):
        window = []
        for frame_num in range(sequence_length):
            res = np.load(os.path.join(DATA_PATH, action, str(sequence), "{}.npy".format(frame_num)))
            window.append(res)
        sequences.append(window)
        labels.append(label_map[action])
        
X = np.array(sequences)
labels_t = torch.tensor(labels, dtype=torch.long)
y = torch.nn.functional.one_hot(labels_t, num_classes=len(actions)).to(torch.float32)
num_pose_landmarks = 33
num_hand_landmarks = 21
pose_landmark_size = 4  # x, y, z, visibility
hand_landmark_size = 3  # x, y, z

# Calculate the total number of values for pose landmarks (excluding visibility)
pose_spatial_size = num_pose_landmarks * 3  # x, y, z

# Calculate the starting and ending indices
pose_start = 0
pose_end = pose_start + pose_spatial_size

# Left hand landmarks
left_hand_start = pose_end
left_hand_end = left_hand_start + num_hand_landmarks * hand_landmark_size

# Right hand landmarks
right_hand_start = left_hand_end
right_hand_end = right_hand_start + num_hand_landmarks * hand_landmark_size

# Total spatial size
spatial_size = right_hand_end  # End index of spatial coordinates
import random

NUM_AUG_PER_SEQUENCE = 6         # how many synthetic versions per sequence
TARGET_SEQ_LEN = 40              # keep output length consistent
ALLOW_FLIP = True                # flip only if your classes are LR-invariant
SEED = 42
random.seed(SEED); np.random.seed(SEED)

def split_spatial_and_extras(vec):
    """Return (spatial_xyz [3K], extras [rest], K landmarks)."""
    D = len(vec)
    K = (D // 3)  # largest integer K such that 3K <= D
    # keep only full triplets as spatial; remainder is extras
    spatial_D = 3 * K
    spatial = vec[:spatial_D].copy()
    extras = vec[spatial_D:].copy()  # encodings you appended
    return spatial, extras, K

def reshape_xyz(spatial_flat):
    """(3K,) -> (K,3)"""
    return spatial_flat.reshape(-1, 3)

def flatten_xyz(spatial_xyz):
    """(K,3) -> (3K,)"""
    return spatial_xyz.reshape(-1)

# ------------------------------
# Spatial (per-frame) augmentations
# ------------------------------
def add_noise(spatial_xyz, std=0.01):
    return spatial_xyz + np.random.normal(0, std, spatial_xyz.shape)

def center_of_mass(spatial_xyz, indices=None):
    """Center around selected indices (e.g., torso); fallback to all points."""
    if indices is None or len(indices) == 0:
        return spatial_xyz.mean(axis=0, keepdims=True)
    return spatial_xyz[indices].mean(axis=0, keepdims=True)

def affine(spatial_xyz, translate_std=0.02, scale_range=(0.9, 1.1),
           rotate_deg=15, anchor_idx=None):
    """Small translation/scale/rotation (in XY), centered around anchor."""
    xyz = spatial_xyz.copy()
    # choose anchor (e.g., mean of all points) as default
    anchor = center_of_mass(xyz) if anchor_idx is None else xyz[[anchor_idx]]
    xyz_centered = xyz - anchor

    # rotation in XY plane
    theta = np.deg2rad(np.random.uniform(-rotate_deg, rotate_deg))
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta),  np.cos(theta)]])
    xy = xyz_centered[:, :2] @ R.T
    xyz_centered = np.concatenate([xy, xyz_centered[:, 2:3]], axis=1)

    # isotropic scaling
    s = np.random.uniform(*scale_range)
    xyz_centered *= s

    # translation in XYZ
    t = np.random.normal(0, translate_std, (1, 3))
    xyz_aug = xyz_centered + anchor + t
    return xyz_aug

def flip_horizontal(spatial_xyz):
    """Flip X; NOTE: does NOT swap left/right indices (you can add that if needed)."""
    xyz = spatial_xyz.copy()
    xyz[:, 0] *= -1
    return xyz

def random_zero_landmarks(spatial_xyz, prob=0.1):
    """Randomly zero-out entire landmarks (simulate detector drop)."""
    xyz = spatial_xyz.copy()
    mask = np.random.rand(xyz.shape[0]) < prob
    xyz[mask] = 0.0
    return xyz

def hand_local_jitter(spatial_xyz, left_idx=None, right_idx=None, std=0.01):
    """Extra noise on hand subsets if you have indices (pass lists); safe no-op otherwise."""
    xyz = spatial_xyz.copy()
    if left_idx:
        xyz[left_idx] += np.random.normal(0, std, (len(left_idx), 3))
    if right_idx:
        xyz[right_idx] += np.random.normal(0, std, (len(right_idx), 3))
    return xyz

# ------------------------------
# Temporal augmentations (sequence-level)
# ------------------------------
def time_stretch(seq, factor):
    """Resample to new length len*factor via linear interp; returns float then reinterp back to target."""
    T, D = seq.shape
    new_T = max(2, int(round(T * factor)))
    src = np.arange(T)
    dst = np.linspace(0, T - 1, new_T)
    out = np.empty((new_T, D), dtype=seq.dtype)
    for d in range(D):
        out[:, d] = np.interp(dst, src, seq[:, d])
    return out

def time_warp(seq, max_warp=0.15):
    """Nonlinear time warp by random smooth curve; keeps length."""
    T, D = seq.shape
    # generate a smooth monotonic mapping using random control points
    K = 4
    ctrl_x = np.linspace(0, 1, K)
    ctrl_y = np.clip(ctrl_x + np.random.uniform(-max_warp, max_warp, K), 0, 1)
    ctrl_y[0], ctrl_y[-1] = 0, 1
    # piecewise-linear warp
    x = np.linspace(0, 1, T)
    y = np.interp(x, ctrl_x, ctrl_y) * (T - 1)
    out = np.empty_like(seq)
    for d in range(D):
        out[:, d] = np.interp(np.arange(T), y, seq[:, d])
    return out

def random_frame_drop(seq, drop_prob=0.1):
    """Drop random frames then resample back to original length."""
    T, D = seq.shape
    keep_mask = np.random.rand(T) > drop_prob
    if keep_mask.sum() < 2:
        keep_mask[np.random.randint(0, T, size=2)] = True
    kept = seq[keep_mask]
    # resample to original length
    src = np.linspace(0, 1, kept.shape[0])
    dst = np.linspace(0, 1, T)
    out = np.empty_like(seq)
    for d in range(D):
        out[:, d] = np.interp(dst, src, kept[:, d])
    return out

def temporal_jitter(seq, max_shift=2):
    """Circularly shift sequence by small frames."""
    T, _ = seq.shape
    k = np.random.randint(-max_shift, max_shift + 1)
    if k == 0:
        return seq
    return np.roll(seq, shift=k, axis=0)

# ------------------------------
# Compose augmentations
# ------------------------------
def augment_sequence(frames_matrix, left_idx=None, right_idx=None):
    """
    frames_matrix: [T, D] stacked frames for one sequence.
    left_idx/right_idx: optional lists of landmark indices for hands (to jitter locally).
    Returns an augmented [T, D] matrix.
    """
    T, D = frames_matrix.shape

    # -------- temporal pipeline (choose 1-2 randomly) --------
    seq = frames_matrix.copy()
    if np.random.rand() < 0.7:  # speed up/slow down then re-sample to TARGET_SEQ_LEN
        factor = np.random.uniform(0.8, 1.25)
        seq = time_stretch(seq, factor)
        # bring back to TARGET_SEQ_LEN
        seq = time_stretch(seq, TARGET_SEQ_LEN / seq.shape[0])
    if np.random.rand() < 0.5:
        seq = time_warp(seq)
    if np.random.rand() < 0.5:
        seq = random_frame_drop(seq, drop_prob=np.random.uniform(0.05, 0.2))
    if np.random.rand() < 0.5:
        seq = temporal_jitter(seq, max_shift=2)

    # ensure length
    if seq.shape[0] != TARGET_SEQ_LEN:
        seq = time_stretch(seq, TARGET_SEQ_LEN / seq.shape[0])

    # -------- per-frame spatial pipeline --------
    out = np.empty_like(seq)
    for t in range(TARGET_SEQ_LEN):
        vec = seq[t]
        spatial, extras, K = split_spatial_and_extras(vec)
        xyz = reshape_xyz(spatial)

        # apply spatial augmentations
        if np.random.rand() < 0.9:
            xyz = add_noise(xyz, std=np.random.uniform(0.005, 0.02))
        if np.random.rand() < 0.9:
            xyz = affine(
                xyz,
                translate_std=np.random.uniform(0.0, 0.03),
                scale_range=(0.9, 1.12),
                rotate_deg=np.random.uniform(5, 20)
            )
        if ALLOW_FLIP and np.random.rand() < 0.2:
            xyz = flip_horizontal(xyz)
        if np.random.rand() < 0.25:
            xyz = random_zero_landmarks(xyz, prob=np.random.uniform(0.05, 0.15))
        if np.random.rand() < 0.5:
            xyz = hand_local_jitter(
                xyz,
                left_idx=left_idx,
                right_idx=right_idx,
                std=np.random.uniform(0.005, 0.02)
            )

        out[t] = np.concatenate([flatten_xyz(xyz), extras])
    return out


import os
import numpy as np
import shutil

# Define paths
ORIGINAL_DATA_PATH = "Rework_Data"  # Assuming data is already normalized
AUGMENTED_DATA_PATH = "Rework_MP_Data_test_augmented"

# Ensure the augmented data directory exists
if os.path.exists(AUGMENTED_DATA_PATH):
    shutil.rmtree(AUGMENTED_DATA_PATH)  # Clear previous augmented data
shutil.copytree(ORIGINAL_DATA_PATH, AUGMENTED_DATA_PATH)  # Copy structure of original data

# Temporal warping

# Define list of augmentation functions
augmentations = [
    augment_sequence
]

def load_sequence(base_dir, action, sequence, seq_len):
    """Load one full sequence [seq_len, feature_dim] or return None if any frame missing."""
    window = []
    for frame_num in range(seq_len):
        npy_path = os.path.join(base_dir, action, str(sequence), f"{frame_num}.npy")
        if not os.path.exists(npy_path):
            return None
        window.append(np.load(npy_path))
    return np.stack(window, axis=0)  # [T, F]

def apply_augmentation_to_sequence(seq_arr, augment_fn, spatial_size):
    """
    seq_arr: [T, F] (F = spatial_size + extra_features)
    augment only the spatial slice per-frame, keep additional features as-is.
    """
    aug_frames = []
    for frame in seq_arr:  # frame: [F]
        spatial = frame[:spatial_size]
        extra   = frame[spatial_size:]
        spatial_aug = augment_fn(spatial.copy())
        aug_frames.append(np.concatenate([spatial_aug, extra], axis=0))
    return np.stack(aug_frames, axis=0)

# -------------------------------------------------
# 1) Load ONLY original data
# -------------------------------------------------
sequences, labels = [], []
for action in actions:
    for sequence in range(no_sequences):
        seq = load_sequence(ORIGINAL_DATA_PATH, action, sequence, sequence_length)
        if seq is None:
            # Skip incomplete sequences
            continue
        sequences.append(seq)                    # [T, F]
        labels.append(label_map[action])


X = np.array(sequences, dtype=np.float32)        # [N, T, F]
print(X.shape)
y = np.array(labels,   dtype=np.int64)           # [N]

# -------------------------------------------------
# 2) Split FIRST (no augmentation leakage)
# -------------------------------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# -------------------------------------------------
# 3) Augment ONLY the training set (in-memory)
# -------------------------------------------------
augmented = []
aug_labels = []

for seq_arr, lab in zip(X_train, y_train):
    for aug in augmentations:
        # aug_seq = apply_augmentation_to_sequence(seq_arr, aug, spatial_size)
        aug_seq = augment_sequence(seq_arr)
        augmented.append(aug_seq)
        aug_labels.append(lab)

if augmented:
    X_train = np.concatenate([X_train, np.stack(augmented, axis=0)], axis=0)
    y_train = np.concatenate([y_train, np.array(aug_labels, dtype=np.int64)], axis=0)

# (Optional) shuffle train after augmentation
perm = np.random.permutation(len(X_train))
X_train, y_train = X_train[perm], y_train[perm]

# -------------------------------------------------
# 4) Convert labels to one-hot (like your code)
# -------------------------------------------------
y_train_t = torch.tensor(y_train, dtype=torch.long)
y_val_t   = torch.tensor(y_val,   dtype=torch.long)
y_test_t  = torch.tensor(y_test,  dtype=torch.long)

y_train = torch.nn.functional.one_hot(y_train_t, num_classes=len(actions)).to(torch.float32)
y_val   = torch.nn.functional.one_hot(y_val_t,   num_classes=len(actions)).to(torch.float32)
y_test  = torch.nn.functional.one_hot(y_test_t,  num_classes=len(actions)).to(torch.float32)

# If you want tensors for X as well:
X_train = torch.tensor(X_train, dtype=torch.float32)
X_val  = torch.tensor(X_val,   dtype=torch.float32)
X_test  = torch.tensor(X_test,  dtype=torch.float32)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
# Prepare the Data
# Assuming X_train, y_train, X_val, y_val are available as NumPy arrays or PyTorch tensors
# Example:
# X_train: (num_samples, 30, 369)
# y_train: (num_samples, num_actions) one-hot or (num_samples,) class indices

# Convert to PyTorch tensors if they are NumPy arrays
num_actions = len(actions)
def prepare_tensor(data, num_actions):
    if isinstance(data, np.ndarray):
        tensor = torch.tensor(data, dtype=torch.float32)
    elif isinstance(data, torch.Tensor):
        tensor = data.float()
    else:
        raise ValueError("Unsupported data type")
    return tensor

X_train_tensor = prepare_tensor(X_train, num_actions)
X_val_tensor = prepare_tensor(X_val, num_actions)

# Handle labels
def prepare_labels(labels, num_actions):
    if isinstance(labels, np.ndarray):
        if labels.ndim > 1 and labels.shape[1] == num_actions:
            # One-hot encoded
            tensor = torch.argmax(torch.tensor(labels, dtype=torch.float32), dim=1)
        else:
            # Class indices
            tensor = torch.tensor(labels, dtype=torch.long)
    elif isinstance(labels, torch.Tensor):
        if labels.ndim > 1 and labels.size(1) == num_actions:
            tensor = torch.argmax(labels, dim=1)
        else:
            tensor = labels.long()
    else:
        raise ValueError("Unsupported label data type")
    return tensor

y_train_tensor = prepare_labels(y_train, num_actions)
y_val_tensor = prepare_labels(y_val, num_actions)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import math

# Positional Encoding
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, dropout=0.2, max_len=5000):
#         super(PositionalEncoding, self).__init__()
#         self.dropout = nn.Dropout(p=dropout)
#
#         # Create a long enough 'pe' matrix
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() *
#                              (-torch.log(torch.tensor(10000.0)) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)  # even indices
#         pe[:, 1::2] = torch.cos(position * div_term)  # odd indices
#         pe = pe.unsqueeze(1)  # (max_len, 1, d_model)
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         """
#         Args:
#             x: Tensor of shape (seq_len, batch_size, d_model)
#         Returns:
#             Tensor of shape (seq_len, batch_size, d_model)
#         """
#         x = x + self.pe[:x.size(0), :]
#         return self.dropout(x)

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model
        self.max_len = max_len

        # Precompute positional encodings for the maximum sequence length
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)  # even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # odd indices
        pe = pe.unsqueeze(0).transpose(0, 1)  # (max_len, 1, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (seq_len, batch_size, d_model)
        Returns:
            Tensor of shape (seq_len, batch_size, d_model)
        """
        # Dynamically select positional encodings based on the sequence length
        seq_len = x.size(0)
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len {self.max_len}")
        x = x + self.pe[:seq_len, :]
        return self.dropout(x)


class TransformerClassifier(nn.Module):
    def __init__(self, input_size, d_model, nhead, num_encoder_layers,
                 dim_feedforward, num_actions, dropout, max_seq_length=40):
        super(TransformerClassifier, self).__init__()

        # 1D Convolutional layer
        self.conv1d = nn.Conv1d(
            in_channels=input_size,  # Number of input features (457)
            out_channels=d_model,    # Output channels (same as d_model for compatibility)
            kernel_size=3,           # Kernel size (adjust as needed)
            padding=1                # Padding to maintain sequence length
        )
        self.conv_residual = nn.Linear(input_size, d_model)
        self.conv_norm = nn.LayerNorm(d_model)
        # Linear layer to project input to d_model
        self.input_linear = nn.Linear(d_model, d_model)

        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, dropout, max_seq_length)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.transformer_norm = nn.LayerNorm(d_model)
        # Classifier
        self.classifier = nn.Linear(d_model, num_actions)
        self.dropout = nn.Dropout(dropout)
        self.cache = None
        self.max_seq_length = max_seq_length

    def reset_cache(self):
        self.cache = None

    def forward(self, src, update_cache=True):
        """
        Args:
            src: Tensor of shape (batch_size, seq_len, input_size)
        Returns:
            out: Tensor of shape (batch_size, num_actions)
        """
        # Apply 1D Convolution
        # Input shape: (batch_size, seq_len, input_size)
        # Conv1d expects (batch_size, input_size, seq_len), so we transpose
        src_residual = self.conv_residual(src)
        src = src.transpose(1, 2)  # (batch_size, input_size, seq_len)
        src = self.conv1d(src)     # (batch_size, d_model, seq_len)
        src = src.transpose(1, 2)  # (batch_size, seq_len, d_model)
        src = self.conv_norm(src+src_residual)
        # Project to d_model
        src = self.input_linear(src)  # (batch_size, seq_len, d_model)

        # Transpose for Transformer: (seq_len, batch_size, d_model)
        src = src.transpose(0, 1)

        # Update cache (if enabled)
        if self.cache is None:
            self.cache = src
        else:
            if update_cache:
                self.cache = torch.cat([self.cache, src], dim=0)
                # Truncate cache if it exceeds max_seq_length
                if self.cache.size(0) > self.max_seq_length:
                    self.cache = self.cache[-self.max_seq_length:, :, :]

        # Add positional encoding
        src = self.positional_encoding(src)

        # Pass through Transformer encoder
        memory = self.transformer_encoder(src)  # (seq_len, batch_size, d_model)
        memory = self.transformer_norm(memory + src)
        # Aggregate the outputs (e.g., take the mean over the sequence)
        memory = memory.mean(dim=0)  # (batch_size, d_model)
        memory = self.dropout(memory)

        # Classifier
        out = self.classifier(memory)  # (batch_size, num_actions)
        return out

batch_size = 32
seq_len = 40
input_size = 457
# Initialize the model
num_actions = actions.shape[0]  # Replace with your actual number of actions

# Initialize the Model
model = TransformerClassifier(
    input_size=input_size,
    d_model=256,
    nhead=4,
    num_encoder_layers=2,
    dim_feedforward=1024,
    num_actions=num_actions,
    dropout=0.5,  # New parameter: Number of specialists
    max_seq_length=seq_len
)

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Define Loss Function and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Create TensorDatasets and DataLoaders
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# Training Loop
num_epochs = 20  # Adjust as needed

for epoch in range(num_epochs):
    model.train()
    total_loss = 0

    for batch_X, batch_y in train_loader:
        batch_X = batch_X.to(device)  # Shape: (batch_size, seq_len, input_size)
        batch_y = batch_y.to(device)  # Shape: (batch_size)

        optimizer.zero_grad()

        outputs = model(batch_X,update_cache=False)  # Shape: (batch_size, num_actions)
        loss = criterion(outputs, batch_y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_train_loss = total_loss / len(train_loader)

    # Validation
    model.eval()
    total_val_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            outputs = model(batch_X,update_cache=False)
            loss = criterion(outputs, batch_y)
            total_val_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()

    avg_val_loss = total_val_loss / len(val_loader)
    val_accuracy = 100 * correct / total

    print(f"Epoch [{epoch+1}/{num_epochs}], "
            f"Train Loss: {avg_train_loss:.4f}, "
            f"Val Loss: {avg_val_loss:.4f}, "
            f"Val Accuracy: {val_accuracy:.2f}%")

torch.save(model.state_dict(), 'rework_model/n3_short_dict.pth')
torch.save(model, 'rework_model/n3_short.pth')
# from torchviz import make_dot
# from torchinfo import summary
# # Initialize the Model
# model = TransformerClassifier(
#     input_size=input_size,
#     d_model=256,
#     nhead=8,
#     num_encoder_layers=2,
#     dim_feedforward=1024,
#     num_actions=num_actions,
#     dropout=0.1,
#     max_seq_length=seq_len
# )
# 
# # --- ADD THIS PART TO GET THE SUMMARY ---
# # Define the input size for a batch: (batch_size, seq_len, input_size)
# batch_input_size = (batch_size, seq_len, input_size) # e.g., (32, 40, 457)
# 
# # Print the model summary
# print("="*80)
# print("Model Summary:")
# summary(model, input_size=batch_input_size, col_names=["input_size", "output_size", "num_params", "mult_adds"], verbose=1)
# print("="*80)
# --- END OF SUMMARY PART ---

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# --- Ensure you have your test data and trained model ready ---
# Assuming 'model' is your trained TransformerClassifier
# Assuming 'X_test', 'y_test', and 'actions' arrays are available

# 1. Prepare the test data with a DataLoader
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
# Ensure y_test is a flat array of class indices, not one-hot encoded
if y_test.ndim > 1:
    y_test_indices = np.argmax(y_test, axis=1)
else:
    y_test_indices = y_test
print(X_test.shape)
y_test_tensor = torch.tensor(y_test_indices, dtype=torch.long)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)  # Ensure drop_last=True

# 2. Get model predictions on the test set
model.eval()  # Set the model to evaluation mode
yhat_all = []
ytrue_all = []