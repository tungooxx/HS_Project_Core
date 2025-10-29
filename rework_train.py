import cv2
import numpy as np
import os
from matplotlib import pyplot as plt
import time
import math
import torch
from collections import Counter
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
# from tensorflow.keras.utils import to_categorical
DATA_PATH = os.path.join('Rework_Data')
actions = np.array(["Xin chao","Tu Choi","Le Halloween","Ruc Ro","May Man","Xin loi",
                    "Dia Chi","San Truong","Thay","Toi","Nhan Vien","Khong quen","Nghi Hoc",
                    "Tiep tan","Ngay nay","Cam on","Ky nang","Hap dan","Thuong Xuyen", "Cam Trai",
                    "Kha Nang", "Di Dao"])
no_sequences = 10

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

def add_noise(spatial_coords, noise_level=0.05):
    noise = np.random.normal(0, noise_level, spatial_coords.shape)
    return spatial_coords + noise

def scale_keypoints(spatial_coords, scale=1.1):
    return spatial_coords * scale

def rotate_keypoints(spatial_coords, angle_degrees=15):
    angle_rad = np.deg2rad(angle_degrees)
    rotation_matrix = np.array([[np.cos(angle_rad), -np.sin(angle_rad)],
                                [np.sin(angle_rad),  np.cos(angle_rad)]])
    spatial_coords_reshaped = spatial_coords.reshape(-1, 3)
    xy_coords = spatial_coords_reshaped[:, :2]
    rotated_xy = np.dot(xy_coords, rotation_matrix)
    spatial_coords_reshaped[:, :2] = rotated_xy
    return spatial_coords_reshaped.flatten()
def flip_keypoints(spatial_coords):
    spatial_coords_reshaped = spatial_coords.reshape(-1, 3)
    spatial_coords_reshaped[:, 0] = -spatial_coords_reshaped[:, 0]  # Flip x-coordinate
    return spatial_coords_reshaped.flatten()
def random_zero_out(spatial_coords, start_idx=0, zero_prob=0.2):
    # Iterate over the specified range and randomly set landmarks to zero
    for i in range(start_idx, len(spatial_coords)):
        if np.random.rand() < zero_prob:  # Randomly decide to zero out
            spatial_coords[i] = 0.0
    return spatial_coords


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
    add_noise,
    lambda x: scale_keypoints(x, scale=1.1),
    lambda x: scale_keypoints(x, scale=0.9),
    lambda x: rotate_keypoints(x, angle_degrees=15),
    lambda x: rotate_keypoints(x, angle_degrees=-15),
    flip_keypoints,
    random_zero_out
]

# # Iterate over each action, sequence, and frame in the original data directory
# for action in os.listdir(ORIGINAL_DATA_PATH):
#     action_dir = os.path.join(ORIGINAL_DATA_PATH, action)
#     for sequence in os.listdir(action_dir):
#         sequence_dir = os.path.join(action_dir, sequence)
#         for filename in os.listdir(sequence_dir):
#             if filename.endswith('.npy'):
#                 npy_path = os.path.join(sequence_dir, filename)
# 
#                 # Load the original keypoints
#                 keypoints = np.load(npy_path)
#                 # Separate spatial coordinates and additional features
#                 spatial_coords = keypoints[:spatial_size]
#                 additional_features = keypoints[spatial_size:]
# 
#                 # Apply each augmentation and save the result
#                 for idx, augment_fn in enumerate(augmentations):
#                     augmented_spatial_coords = augment_fn(spatial_coords.copy())
# 
#                     # Recombine augmented spatial coordinates with additional features
#                     augmented_keypoints = np.concatenate([augmented_spatial_coords, additional_features])
# 
#                     # Define a new filename for the augmented data
#                     aug_filename = filename.replace('.npy', f'_aug_{idx}.npy')
#                     aug_npy_path = os.path.join(AUGMENTED_DATA_PATH, action, sequence, aug_filename)
# 
#                     # Save the augmented keypoints
#                     np.save(aug_npy_path, augmented_keypoints)
# import os
# import numpy as np
# from sklearn.model_selection import GroupShuffleSplit
# sequences, labels, groups = [], [], []
# 
# # Paths for original and augmented data
# DATA_PATH = "Rework_Data"
# AUGMENTED_DATA_PATH = "Rework_MP_Data_test_augmented"
# 
# # Define all augmentation suffixes, including the original data (no suffix)
# aug_suffixes = ["", "_aug_0", "_aug_1", "_aug_2", "_aug_3", "_aug_4", "_aug_5", "_aug_6"]
# 
# for action in actions:
#     for sequence in range(no_sequences):
#         for aug_suffix in aug_suffixes:
#             # Determine the correct data path
#             data_path = DATA_PATH if aug_suffix == "" else AUGMENTED_DATA_PATH
#             window = []
#             for frame_num in range(sequence_length):
#                 npy_path = os.path.join(data_path, action, str(sequence), f"{frame_num}{aug_suffix}.npy")
# 
#                 # Check if the .npy file exists before loading
#                 if os.path.exists(npy_path):
#                     res = np.load(npy_path)
#                     window.append(res)
#                 else:
#                     # If any frame is missing, we skip this sequence
#                     print(f"File not found: {npy_path}")
#                     break  # Exit the inner loop
#             else:
#                 # Only append if the full sequence was loaded
#                 sequences.append(window)
#                 labels.append(label_map[action])
#                 groups.append((action, sequence))
#                 continue  # Proceed to the next augmentation
#             # If we exited the loop due to a missing frame, we log and continue
#             print(
#                 f"Skipped incomplete sequence for action '{action}', sequence '{sequence}', augmentation '{aug_suffix}'")
# from sklearn.model_selection import train_test_split
# 
# # sequences = np.array(sequences)
# # labels = np.array(labels)
# # X_train, X_temp, y_train, y_temp = train_test_split(sequences, labels, test_size=0.3, random_state=42)
# # X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5,random_state=42)
# def sanitize_groups(groups):
#     """
#     Ensure groups is a 1D numpy array of strings.
#     Handles tuples/ints/mixed types/None cleanly.
#     """
#     norm = []
#     for g in groups:
#         if g is None:
#             norm.append("NONE")
#         elif isinstance(g, (tuple, list)):
#             # Join elements as strings; protect against None
#             norm.append("|".join("" if x is None else str(x) for x in g))
#         else:
#             norm.append(str(g))
#     return np.asarray(norm, dtype=np.str_) 
# X = np.array(sequences)
# y = np.array(labels)
# groups = np.array(groups, dtype=object)
# groups = sanitize_groups(groups)
# # Grouped split: keep groups together
# gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
# train_idx, temp_idx = next(gss.split(X, y, groups))
# 
# X_train, y_train, groups_train = X[train_idx], y[train_idx], groups[train_idx]
# X_temp,  y_temp,  groups_temp  = X[temp_idx],  y[temp_idx],  groups[temp_idx]
# 
# gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
# val_idx, test_idx = next(gss2.split(X_temp, y_temp, groups_temp))
# 
# X_val, y_val = X_temp[val_idx],  y_temp[val_idx]
# X_test, y_test = X_temp[test_idx], y_temp[test_idx]
# 
# y_train_t   = torch.tensor(y_train, dtype=torch.long)
# y_val_t     = torch.tensor(y_val, dtype=torch.long)
# y_test_t    = torch.tensor(y_test, dtype=torch.long)
# 
# y_train  = torch.nn.functional.one_hot(y_train_t, num_classes=len(actions)).to(torch.float32)
# y_val    = torch.nn.functional.one_hot(y_val_t,   num_classes=len(actions)).to(torch.float32)
# y_test   = torch.nn.functional.one_hot(y_test_t,  num_classes=len(actions)).to(torch.float32)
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
        sequences.append(seq[:, :258])                    # [T, F]
        labels.append(label_map[action])

X = np.array(sequences, dtype=np.float32)        # [N, T, F]
y = np.array(labels,   dtype=np.int64)           # [N]

# -------------------------------------------------
# 2) Split FIRST (no augmentation leakage)
# -------------------------------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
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
        aug_seq = apply_augmentation_to_sequence(seq_arr, aug, spatial_size)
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
input_size = 258
# Initialize the model
num_actions = actions.shape[0]  # Replace with your actual number of actions

# Initialize the Model
model = TransformerClassifier(
    input_size=input_size,
    d_model=256,
    nhead=8,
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
def class_balanced_weights(y_indices, num_classes, beta=0.999):
    cnt = Counter(y_indices.tolist())
    n = torch.tensor([cnt.get(c, 0) for c in range(num_classes)], dtype=torch.float32)
    effective_num = 1.0 - torch.pow(beta, n)
    w = (1.0 - beta) / (effective_num + 1e-8)
    w = w / w.sum() * num_classes  # normalize
    return w

cb_weight = class_balanced_weights(y_train_tensor.cpu(), len(actions)).to(device)
criterion = torch.nn.CrossEntropyLoss(weight=cb_weight, label_smoothing=0.05)
optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)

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

torch.save(model.state_dict(), 'rework_model/n3_dict.pth')
torch.save(model, 'rework_model/n3.pth')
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
#     num_experts=8,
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
# # --- END OF SUMMARY PART ---
# 
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.metrics import confusion_matrix
# import pandas as pd
# import torch
# 
# # --- Ensure you have your test data and trained model ready ---
# # Assuming 'model' is your trained TransformerClassifier
# # Assuming 'X_test', 'y_test', and 'actions' arrays are available
# 
# # 1. Prepare the test data with a DataLoader
# X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
# # Ensure y_test is a flat array of class indices, not one-hot encoded
# if y_test.ndim > 1:
#     y_test_indices = np.argmax(y_test, axis=1)
# else:
#     y_test_indices = y_test
# 
# y_test_tensor = torch.tensor(y_test_indices, dtype=torch.long)
# test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
# test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
# 
# # 2. Get model predictions on the test set
# model.eval()  # Set the model to evaluation mode
# with torch.no_grad():
#     yhat_logits = model(X_test_tensor)
# yhat = torch.argmax(yhat_logits).cpu().tolist()
# ytrue = np.argmax(y_test, axis=1).tolist() if isinstance(y_test, np.ndarray) else y_test.tolist()
# cm = confusion_matrix(ytrue, yhat)
# print(cm)
# 
# # For better visualization, convert to a Pandas DataFrame
# cm_df = pd.DataFrame(cm,
#                      index=actions,
#                      columns=actions)
# 
# # 4. Create the plot
# plt.style.use('seaborn-v0_8-darkgrid')
# plt.figure(figsize=(15, 12))  # Adjust figure size for better readability
# sns.heatmap(cm_df,
#             annot=True,  # Show the numbers in each cell
#             fmt='d',  # Format as integer
#             cmap='Blues')  # Color scheme
# 
# plt.title('Confusion Matrix for Sign Language Recognition', fontsize=16)
# plt.ylabel('Actual Sign', fontsize=12)
# plt.xlabel('Predicted Sign', fontsize=12)
# plt.xticks(rotation=45, ha='right')
# plt.yticks(rotation=0)
# plt.tight_layout()  # Adjust layout to make sure everything fits
# 
# # 5. Save the plot to a PNG file
# output_filename = 'tf_matrix.png'
# plt.savefig(output_filename, dpi=300)  # dpi for higher resolution
# 
# print(f"\nConfusion matrix saved successfully as '{output_filename}'")