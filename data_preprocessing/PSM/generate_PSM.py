import pandas as pd
import numpy as np
import torch
import os

# === Configuration ===
WIN_SIZE = 100
STRIDE = 25  # Changed from 10 to 25: 75% overlap instead of 90% overlap
             # This balances sample diversity and training efficiency for Masked Reconstruction
DATA_PATH = 'data_preprocessing/PSM'
OUT_PATH = 'data/PSM'

# === Episode Splitting Configuration ===
# Enable episode splitting to avoid windows crossing episode boundaries
# This is important for batch/cyclical data (e.g., oven runs)
ENABLE_EPISODE_SPLITTING = True  # Set to False to use original direct windowing
EPISODE_LENGTH = 1000  # Fixed length for each episode (curve) in timesteps
MIN_EPISODE_LENGTH = WIN_SIZE  # Minimum episode length (must be >= WIN_SIZE to generate at least one window)

def create_windows(data, window_size, stride):
    """
    Create sliding windows from time series data (original method).
    Windows may cross episode boundaries if data contains multiple episodes.
    """
    if len(data) < window_size:
        return np.empty((0, data.shape[1], window_size))
    n_samples = (len(data) - window_size) // stride + 1
    samples = []
    for i in range(n_samples):
        start = i * stride
        end = start + window_size
        samples.append(data[start:end, :])
    return np.array(samples).transpose(0, 2, 1)

def split_to_episodes(data, episode_length=1000, min_episode_length=100):
    """
    Split time series data into multiple independent episodes (curves) using fixed length.
    
    This prevents windows from crossing episode boundaries, which is important for:
    - Batch/cyclical processes (e.g., oven runs)
    - Maintaining episode integrity in SSL training
    
    Args:
        data: numpy array of shape (n_timesteps, n_channels)
        episode_length: Fixed length for each episode in timesteps
        min_episode_length: Minimum episode length (episodes shorter than this are skipped)
    
    Returns:
        episodes: list of numpy arrays, each array is an episode
    """
    episodes = []
    
    for i in range(0, len(data), episode_length):
        episode = data[i:i+episode_length]
        if len(episode) >= min_episode_length:
            episodes.append(episode)
    
    return episodes

def create_windows_from_episodes(episodes, window_size, stride):
    """
    Create windows from multiple episodes (curves).
    Each window only comes from one episode, preventing boundary crossing.
    
    Args:
        episodes: list of numpy arrays, each array is an episode
        window_size: Size of each window
        stride: Stride for sliding window
    
    Returns:
        windows: numpy array of shape (n_windows, n_channels, window_size)
    """
    all_windows = []
    
    for episode_idx, episode in enumerate(episodes):
        if len(episode) < window_size:
            # Episode too short, skip it
            continue
        
        # Create windows strictly within this episode
        n_samples = (len(episode) - window_size) // stride + 1
        for i in range(n_samples):
            start = i * stride
            end = start + window_size
            window = episode[start:end, :]
            all_windows.append(window)
    
    if len(all_windows) == 0:
        # Return empty array with correct shape
        if len(episodes) > 0 and len(episodes[0]) > 0:
            n_channels = episodes[0].shape[1]
            return np.empty((0, n_channels, window_size))
        else:
            return np.empty((0, window_size, 0))
    
    return np.array(all_windows).transpose(0, 2, 1)  # (n_windows, n_channels, window_size)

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
    print(f"\n{'='*60}")
    print("Configuration:")
    print(f"{'='*60}")
    print(f"Window Size: {WIN_SIZE} timesteps")
    print(f"Stride: {STRIDE} timesteps")
    overlap_pct = (1 - STRIDE / WIN_SIZE) * 100
    print(f"Overlap: {overlap_pct:.1f}% ({WIN_SIZE - STRIDE} timesteps)")
    print(f"Episode Splitting: {'ENABLED' if ENABLE_EPISODE_SPLITTING else 'DISABLED'}")
    if ENABLE_EPISODE_SPLITTING:
        print(f"  Episode Length: {EPISODE_LENGTH} timesteps")
        print(f"  Min Episode Length: {MIN_EPISODE_LENGTH} timesteps")
    print(f"{'='*60}\n")
    
    # 1. Read CSV files (skip first column timestamp)
    # === Key fix: .fillna(0) to fill missing values ===
    df_train = pd.read_csv(os.path.join(DATA_PATH, 'train.csv')).iloc[:, 1:].fillna(0)
    df_test  = pd.read_csv(os.path.join(DATA_PATH, 'test.csv')).iloc[:, 1:].fillna(0)
    
    # Read Labels
    # Note: If label file doesn't exist, generate dummy labels with all zeros
    test_labels_vals = None
    test_label_path = os.path.join(DATA_PATH, 'test_label.csv')
    if os.path.exists(test_label_path):
        df_test_labels = pd.read_csv(test_label_path).iloc[:, 1:].fillna(0)
        test_labels_vals = df_test_labels.values.flatten().astype(int)
        print(f"Loaded test labels: {len(test_labels_vals)} labels")
    else:
        print("Warning: test_label.csv not found, using dummy labels (all zeros).")
        test_labels_vals = np.zeros(len(df_test))

    # 2. Convert to Numpy and clean data (handle Infinity)
    # === Key fix: np.nan_to_num to handle infinity ===
    train_vals = np.nan_to_num(df_train.values.astype(np.float32), posinf=0, neginf=0)
    test_vals  = np.nan_to_num(df_test.values.astype(np.float32), posinf=0, neginf=0)
    
    print(f"\nData shapes:")
    print(f"  Train: {train_vals.shape}")
    print(f"  Test: {test_vals.shape}")
    print(f"  Train NaN check: {np.isnan(train_vals).any()}") # Should display False
    print(f"  Test NaN check: {np.isnan(test_vals).any()}") # Should display False

    # 3. Episode Splitting and Window Creation
    if ENABLE_EPISODE_SPLITTING:
        print(f"\n{'='*60}")
        print("Step 1: Splitting data into episodes (curves)...")
        print(f"{'='*60}")
        
        # Split training data into episodes
        train_episodes = split_to_episodes(train_vals, EPISODE_LENGTH, MIN_EPISODE_LENGTH)
        print(f"Train: Split into {len(train_episodes)} episodes")
        for i, episode in enumerate(train_episodes[:5]):  # Show first 5
            print(f"  Episode {i+1}: length={len(episode)}")
        if len(train_episodes) > 5:
            print(f"  ... and {len(train_episodes) - 5} more episodes")
        
        # Split test data into episodes
        test_episodes = split_to_episodes(test_vals, EPISODE_LENGTH, MIN_EPISODE_LENGTH)
        print(f"\nTest: Split into {len(test_episodes)} episodes")
        for i, episode in enumerate(test_episodes[:5]):  # Show first 5
            print(f"  Episode {i+1}: length={len(episode)}")
        if len(test_episodes) > 5:
            print(f"  ... and {len(test_episodes) - 5} more episodes")
        
        print(f"\n{'='*60}")
        print("Step 2: Creating windows from episodes...")
        print(f"{'='*60}")
        
        # Create windows from episodes (each window only from one episode)
        X_train = create_windows_from_episodes(train_episodes, WIN_SIZE, STRIDE)
        y_train = np.zeros(len(X_train))  # All training data is normal
        
        X_test = create_windows_from_episodes(test_episodes, WIN_SIZE, WIN_SIZE)  # Non-overlapping for test
        
        print(f"Train windows: {X_train.shape}")
        print(f"Test windows: {X_test.shape}")
        
        # Assign labels to test windows based on episode labels
        # For episode-based labeling: if episode contains any anomaly, all windows from that episode are labeled as anomaly
        y_test = []
        window_idx = 0
        for episode_idx, episode in enumerate(test_episodes):
            if len(episode) < WIN_SIZE:
                continue  # Skip episodes too short
            
            # Calculate how many windows this episode generates
            n_windows = (len(episode) - WIN_SIZE) // WIN_SIZE + 1
            
            # Calculate the label for this episode
            # Find the corresponding label range in original test_labels_vals
            episode_start_in_original = episode_idx * EPISODE_LENGTH
            episode_end_in_original = min(episode_start_in_original + len(episode), len(test_labels_vals))
            
            if episode_end_in_original > episode_start_in_original:
                episode_labels = test_labels_vals[episode_start_in_original:episode_end_in_original]
                episode_label = 1 if np.sum(episode_labels) > 0 else 0
            else:
                episode_label = 0
            
            # Assign the same label to all windows from this episode
            for _ in range(n_windows):
                y_test.append(episode_label)
                window_idx += 1
        
        y_test = np.array(y_test[:len(X_test)])  # Ensure length matches
        
    else:
        # Original method: direct windowing without episode splitting
        print("\nSlicing windows (without episode splitting)...")
        X_train = create_windows(train_vals, WIN_SIZE, STRIDE)
        y_train = np.zeros(len(X_train))
        
        X_test = create_windows(test_vals, WIN_SIZE, WIN_SIZE)
        
        # Assign labels to test windows (window-based labeling)
        y_test = []
        n_test_windows = len(X_test)
        for i in range(n_test_windows):
            s = i * WIN_SIZE
            e = s + WIN_SIZE
            if e > len(test_labels_vals): break
            label = 1 if np.sum(test_labels_vals[s:e]) > 0 else 0
            y_test.append(label)
        y_test = np.array(y_test)
    
    # 4. Normalize each window independently (per-window normalization)
    # This ensures no data leakage: each window is normalized using only its own statistics
    # Method 2: Preserve absolute value information by adding original mean and std as features
    print(f"\n{'='*60}")
    print("Step 3: Normalizing windows...")
    print(f"{'='*60}")
    X_train = normalize_per_window(X_train, preserve_absolute_info=True)
    X_test = normalize_per_window(X_test, preserve_absolute_info=True)
    
    # Print shape information
    print(f"Enhanced train window shape: {X_train.shape} (original: {X_train.shape[1]//3} channels, now {X_train.shape[1]} channels)")
    print(f"Enhanced test window shape: {X_test.shape} (original: {X_test.shape[1]//3} channels, now {X_test.shape[1]} channels)")
    
    print(f"\nTest labels distribution:")
    print(f"  Normal (0): {np.sum(y_test == 0)} windows ({100*np.sum(y_test == 0)/len(y_test):.2f}%)")
    print(f"  Anomaly (1): {np.sum(y_test == 1)} windows ({100*np.sum(y_test == 1)/len(y_test):.2f}%)")

    # 5. Save files
    if not os.path.exists(OUT_PATH): 
        os.makedirs(OUT_PATH)
    
    print(f"\n{'='*60}")
    print(f"Saving cleaned data to {OUT_PATH}...")
    print(f"{'='*60}")
    torch.save({
        'samples': torch.from_numpy(X_train).float(), 
        'labels': torch.from_numpy(y_train).long()
    }, os.path.join(OUT_PATH, 'train.pt'))
    
    torch.save({
        'samples': torch.from_numpy(X_test).float(), 
        'labels': torch.from_numpy(y_test).long()
    }, os.path.join(OUT_PATH, 'test.pt'))
    
    print("✅ Data preprocessing completed!")
    print(f"✅ Saved: {os.path.join(OUT_PATH, 'train.pt')}")
    print(f"✅ Saved: {os.path.join(OUT_PATH, 'test.pt')}")

if __name__ == '__main__':
    main()