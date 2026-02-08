import pandas as pd
import numpy as np
import torch
import os

# === Configuration ===
WIN_SIZE = 100
STRIDE = 10
DATA_PATH = 'data_preprocessing/PSM'
OUT_PATH = 'data/PSM'

def create_windows(data, window_size, stride):
    if len(data) < window_size:
        return np.empty((0, data.shape[1], window_size))
    n_samples = (len(data) - window_size) // stride + 1
    samples = []
    for i in range(n_samples):
        start = i * stride
        end = start + window_size
        samples.append(data[start:end, :])
    return np.array(samples).transpose(0, 2, 1)

def normalize_per_window(windows, epsilon=1e-8, min_std_threshold=1e-5, preserve_absolute_info=True):
    """
    Normalize each window independently to prevent data leakage.
    Each window is normalized using its own mean and std.
    
    Important: Prevents noise amplification in stable windows.
    When a window has very stable data (low std), normalization can amplify
    tiny noise into large fluctuations. We use epsilon in denominator and
    threshold to prevent this issue.
    
    Method 2 Enhancement: Preserve absolute value information by adding
    original mean and std as additional features. This helps maintain
    anomaly detection performance (especially AUROC) while preventing data leakage.
    
    Args:
        windows: numpy array of shape (n_windows, n_channels, window_size)
        epsilon: Small value added to std to prevent division by zero and noise amplification
        min_std_threshold: If std < threshold, treat as constant (no normalization needed)
        preserve_absolute_info: If True, add original mean and std as additional channels
    
    Returns:
        normalized_windows: 
            - If preserve_absolute_info=False: shape (n_windows, n_channels, window_size)
            - If preserve_absolute_info=True: shape (n_windows, n_channels*3, window_size)
              where additional channels are: [normalized_data, mean_repeated, std_repeated]
    """
    normalized_windows = np.zeros_like(windows)
    n_windows = windows.shape[0]
    n_channels = windows.shape[1]
    window_size = windows.shape[2]
    
    # Store original statistics for each window
    original_means = np.zeros((n_windows, n_channels))
    original_stds = np.zeros((n_windows, n_channels))
    
    for i in range(n_windows):
        window = windows[i]  # Shape: (n_channels, window_size)
        # Calculate mean and std for each channel in this window
        mean = np.mean(window, axis=1, keepdims=True)  # Shape: (n_channels, 1)
        std = np.std(window, axis=1, keepdims=True)    # Shape: (n_channels, 1)
        
        # Store original statistics (only from current window - no data leakage)
        original_means[i] = mean.squeeze()
        original_stds[i] = std.squeeze()
        
        # Prevent noise amplification in stable windows
        # If std is too small, the window is essentially constant
        # In this case, we center the data (subtract mean) but don't scale
        # Otherwise, use epsilon in denominator to prevent amplification
        mask_stable = std < min_std_threshold
        std_safe = np.where(mask_stable, 1.0, std + epsilon)
        
        # Normalize: (x - mean) / (std + epsilon)
        # For stable windows (std < threshold), this becomes (x - mean) / 1.0 = (x - mean)
        # This centers the data without amplifying noise
        normalized_windows[i] = (window - mean) / std_safe
    
    # Handle NaN/Inf that might occur during normalization
    normalized_windows = np.nan_to_num(normalized_windows, posinf=0, neginf=0)
    original_means = np.nan_to_num(original_means, posinf=0, neginf=0)
    original_stds = np.nan_to_num(original_stds, posinf=0, neginf=0)
    
    if preserve_absolute_info:
        # Method 2: Add original mean and std as additional channels
        # Repeat mean and std across time dimension to match window_size
        # Shape: (n_windows, n_channels, window_size) -> (n_windows, n_channels, window_size)
        mean_repeated = np.repeat(original_means[:, :, np.newaxis], window_size, axis=2)
        std_repeated = np.repeat(original_stds[:, :, np.newaxis], window_size, axis=2)
        
        # Concatenate: [normalized_data, mean, std]
        # Shape: (n_windows, n_channels*3, window_size)
        enhanced_windows = np.concatenate([
            normalized_windows,  # (n_windows, n_channels, window_size)
            mean_repeated,       # (n_windows, n_channels, window_size)
            std_repeated         # (n_windows, n_channels, window_size)
        ], axis=1)
        
        return enhanced_windows
    else:
        return normalized_windows

def main():
    print(f"Loading CSV files from {DATA_PATH}...")
    
    # 1. Read CSV files (skip first column timestamp)
    # === Key fix: .fillna(0) to fill missing values ===
    df_train = pd.read_csv(os.path.join(DATA_PATH, 'train.csv')).iloc[:, 1:].fillna(0)
    df_val   = pd.read_csv(os.path.join(DATA_PATH, 'val.csv')).iloc[:, 1:].fillna(0)
    df_test  = pd.read_csv(os.path.join(DATA_PATH, 'test.csv')).iloc[:, 1:].fillna(0)
    
    # Read Labels
    # Note: If label file doesn't exist, generate dummy labels with all zeros
    if os.path.exists(os.path.join(DATA_PATH, 'test_label.csv')):
        df_test_labels = pd.read_csv(os.path.join(DATA_PATH, 'test_label.csv')).iloc[:, 1:].fillna(0)
        test_labels_vals = df_test_labels.values.flatten().astype(int)
    else:
        print("Warning: test_label.csv not found, using dummy labels.")
        test_labels_vals = np.zeros(len(df_test))

    # 2. Convert to Numpy and clean data (handle Infinity)
    # === Key fix: np.nan_to_num to handle infinity ===
    train_vals = np.nan_to_num(df_train.values.astype(np.float32), posinf=0, neginf=0)
    val_vals   = np.nan_to_num(df_val.values.astype(np.float32), posinf=0, neginf=0)
    test_vals  = np.nan_to_num(df_test.values.astype(np.float32), posinf=0, neginf=0)

    print(f"Train NaN check: {np.isnan(train_vals).any()}") # Should display False

    # 3. Create windows FIRST (before normalization to prevent data leakage)
    print("Slicing windows...")
    X_train = create_windows(train_vals, WIN_SIZE, STRIDE)
    y_train = np.zeros(len(X_train))
    
    X_val = create_windows(val_vals, WIN_SIZE, STRIDE)
    y_val = np.zeros(len(X_val))
    
    X_test = create_windows(test_vals, WIN_SIZE, WIN_SIZE)
    
    # 4. Normalize each window independently (per-window normalization)
    # This ensures no data leakage: each window is normalized using only its own statistics
    # Method 2: Preserve absolute value information by adding original mean and std as features
    print("Normalizing windows (per-window normalization with absolute info preservation)...")
    X_train = normalize_per_window(X_train, preserve_absolute_info=True)
    X_val = normalize_per_window(X_val, preserve_absolute_info=True)
    X_test = normalize_per_window(X_test, preserve_absolute_info=True)
    
    # Print shape information
    print(f"Enhanced window shape: {X_train.shape} (original: {X_train.shape[1]//3} channels, now {X_train.shape[1]} channels)")
    
    y_test = []
    n_test_windows = len(X_test)
    for i in range(n_test_windows):
        s = i * WIN_SIZE
        e = s + WIN_SIZE
        if e > len(test_labels_vals): break
        label = 1 if np.sum(test_labels_vals[s:e]) > 0 else 0
        y_test.append(label)
    y_test = np.array(y_test)

    # 5. Save files
    if not os.path.exists(OUT_PATH): os.makedirs(OUT_PATH)
    print(f"Saving cleaned data to {OUT_PATH}...")
    torch.save({'samples': torch.from_numpy(X_train).float(), 'labels': torch.from_numpy(y_train).long()}, os.path.join(OUT_PATH, 'train.pt'))
    torch.save({'samples': torch.from_numpy(X_val).float(), 'labels': torch.from_numpy(y_val).long()}, os.path.join(OUT_PATH, 'val.pt'))
    torch.save({'samples': torch.from_numpy(X_test).float(), 'labels': torch.from_numpy(y_test).long()}, os.path.join(OUT_PATH, 'test.pt'))
    print("✅ Data preprocessing completed!")

if __name__ == '__main__':
    main()