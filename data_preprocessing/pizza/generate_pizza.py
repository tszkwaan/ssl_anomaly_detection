import pandas as pd
import numpy as np
import torch
import os
import glob
from sklearn.model_selection import train_test_split

# === Configuration ===
WIN_SIZE = 100
STRIDE_TRAIN = 25  # 75% overlap for training
STRIDE_TEST = 100  # Non-overlapping for testing
DATA_PATH = 'data/pizza'
OUT_PATH = 'data/pizza'

# === Core Sensor Columns ===
# Selected 10 core sensors based on importance and availability
CORE_SENSORS = [
    'CAVITYTEMPERATURE',              # Cavity temperature (most important)
    'PT500TEMPERATURE',               # PT500 temperature probe
    'SETPOINTTEMPERATURE',            # Temperature setpoint
    'OXYGEN',                         # Oxygen sensor
    'OXYGENMANIPULATED',              # Manipulated oxygen value
    'HEATING_MODE_FAN_SPEED',         # Fan speed
    'HEATING_MODE_FAN_DIRECTION',     # Fan direction
    'DOORSTATE',                      # Door state
    'STEAM_ASSIST_LEVEL',             # Steam assist level
    'BAKINGSENSORFINISHCONDITIONCOUNTER'  # Finish condition counter
]

def create_windows(data, window_size, stride):
    """
    Create sliding windows from time series data.
    
    Args:
        data: numpy array of shape (n_timesteps, n_channels)
        window_size: Size of each window
        stride: Stride for sliding window
    
    Returns:
        windows: numpy array of shape (n_windows, n_channels, window_size)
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

def normalize_per_run(windows, run_ids, epsilon=1e-8, min_std_threshold=1e-5):
    """
    Normalize using per-run statistics: mean/std computed from ALL windows
    in the same run (parquet file). This preserves relative patterns within
    each run while equalizing scales across different sensors.
    
    Ideal for mixed-recipe data where different runs may have different
    baseline values but anomalies are deviations within a run.
    
    Args:
        windows: numpy array of shape (n_windows, n_channels, window_size)
        run_ids: numpy array of shape (n_windows,) indicating which run each window belongs to
        epsilon: Small value added to std to prevent division by zero
        min_std_threshold: If std < threshold, treat channel as constant (set to 0)
    
    Returns:
        normalized_windows: numpy array of shape (n_windows, n_channels, window_size)
    """
    normalized = np.zeros_like(windows)
    unique_runs = np.unique(run_ids)
    
    for run_id in unique_runs:
        mask = run_ids == run_id
        run_windows = windows[mask]  # (n_windows_in_run, n_channels, window_size)
        
        # Compute mean/std across ALL timesteps in this run, per channel
        # Reshape: (n_windows, n_channels, window_size) -> (n_channels, total_timesteps)
        n_ch = run_windows.shape[1]
        all_data = run_windows.transpose(1, 0, 2).reshape(n_ch, -1)  # (n_channels, total_time)
        
        run_mean = all_data.mean(axis=1)  # (n_channels,)
        run_std = all_data.std(axis=1)    # (n_channels,)
        
        # Handle near-constant channels
        run_std = np.where(run_std < min_std_threshold, 1.0, run_std + epsilon)
        
        # Broadcast and normalize: (n_channels,) -> (1, n_channels, 1)
        mean_bc = run_mean[np.newaxis, :, np.newaxis]
        std_bc = run_std[np.newaxis, :, np.newaxis]
        
        normalized[mask] = (run_windows - mean_bc) / std_bc
    
    # Handle NaN/Inf
    normalized = np.nan_to_num(normalized, posinf=0, neginf=0)
    
    return normalized

def align_schema(df, core_sensors):
    """
    Align dataframe to core sensor schema.
    Missing columns are filled with 0, extra columns are discarded.
    
    Args:
        df: pandas DataFrame with variable columns
        core_sensors: list of core sensor column names
    
    Returns:
        aligned_df: DataFrame with exactly core_sensors columns
    """
    aligned_df = pd.DataFrame(index=df.index)
    
    for sensor in core_sensors:
        if sensor in df.columns:
            aligned_df[sensor] = df[sensor].fillna(0)
        else:
            # Missing column: fill with 0
            aligned_df[sensor] = 0
    
    return aligned_df

def process_parquet_files(parquet_files, window_size, stride, is_train=True):
    """
    Process parquet files: align schema, create windows, track run_ids.
    
    Args:
        parquet_files: list of parquet file paths
        window_size: Size of each window
        stride: Stride for sliding window
        is_train: If True, use STRIDE_TRAIN; else use STRIDE_TEST
    
    Returns:
        windows: numpy array of shape (n_windows, n_channels, window_size)
        run_ids: numpy array of shape (n_windows,) indicating which file each window came from
    """
    all_windows = []
    all_run_ids = []
    
    print(f"Processing {len(parquet_files)} files...")
    
    for file_idx, file_path in enumerate(parquet_files):
        try:
            # Read parquet file
            df = pd.read_parquet(file_path)
            
            # Align schema to core sensors
            df_aligned = align_schema(df, CORE_SENSORS)
            
            # Convert to numpy and handle missing/inf values
            data = np.nan_to_num(df_aligned.values.astype(np.float32), posinf=0, neginf=0)
            
            # Skip if too short
            if len(data) < window_size:
                continue
            
            # Create windows from this file
            windows = create_windows(data, window_size, stride)
            
            if len(windows) > 0:
                # Assign run_id to all windows from this file
                run_ids = np.full(len(windows), file_idx, dtype=np.int64)
                
                all_windows.append(windows)
                all_run_ids.append(run_ids)
            
            if (file_idx + 1) % 100 == 0:
                print(f"  Processed {file_idx + 1}/{len(parquet_files)} files...")
                
        except Exception as e:
            print(f"  ⚠️  Error processing {os.path.basename(file_path)}: {e}")
            continue
    
    if len(all_windows) == 0:
        raise ValueError("No valid windows created from any files!")
    
    # Concatenate all windows
    X = np.concatenate(all_windows, axis=0)
    run_ids = np.concatenate(all_run_ids, axis=0)
    
    print(f"  Created {len(X)} windows from {len(parquet_files)} files")
    print(f"  Window shape: {X.shape}")
    
    return X, run_ids

def main():
    print("="*60)
    print("PIZZA DATA PREPROCESSING")
    print("="*60)
    print(f"Window Size: {WIN_SIZE} timesteps")
    print(f"Train Stride: {STRIDE_TRAIN} timesteps ({100*(1-STRIDE_TRAIN/WIN_SIZE):.1f}% overlap)")
    print(f"Test Stride: {STRIDE_TEST} timesteps (non-overlapping)")
    print(f"Core Sensors: {len(CORE_SENSORS)} sensors")
    print(f"  {CORE_SENSORS}")
    print("="*60)
    
    # 1. Find all parquet files
    parquet_files = sorted(glob.glob(os.path.join(DATA_PATH, '*.parquet')))
    
    if len(parquet_files) == 0:
        raise FileNotFoundError(f"No parquet files found in {DATA_PATH}")
    
    print(f"\nFound {len(parquet_files)} parquet files")
    
    # 2. Split files into train/val/test (by files, not windows)
    print(f"\n{'='*60}")
    print("Splitting files into train/val/test...")
    print(f"{'='*60}")
    
    # First split: train (70%) vs temp (30%)
    train_files, temp_files = train_test_split(
        parquet_files, 
        test_size=0.3, 
        random_state=42
    )
    
    # Second split: val (15%) vs test (15%) from temp
    val_files, test_files = train_test_split(
        temp_files,
        test_size=0.5,
        random_state=42
    )
    
    print(f"Train files: {len(train_files)} ({100*len(train_files)/len(parquet_files):.1f}%)")
    print(f"Val files:   {len(val_files)} ({100*len(val_files)/len(parquet_files):.1f}%)")
    print(f"Test files:  {len(test_files)} ({100*len(test_files)/len(parquet_files):.1f}%)")
    
    # 3. Process each split
    print(f"\n{'='*60}")
    print("Step 1: Processing files and creating windows...")
    print(f"{'='*60}")
    
    print("\nProcessing TRAIN files...")
    X_train, run_ids_train = process_parquet_files(
        train_files, WIN_SIZE, STRIDE_TRAIN, is_train=True
    )
    
    print("\nProcessing VAL files...")
    X_val, run_ids_val = process_parquet_files(
        val_files, WIN_SIZE, STRIDE_TRAIN, is_train=True
    )
    
    print("\nProcessing TEST files...")
    X_test, run_ids_test = process_parquet_files(
        test_files, WIN_SIZE, STRIDE_TEST, is_train=False
    )
    
    # 4. Normalize windows (per-run normalization)
    print(f"\n{'='*60}")
    print("Step 2: Per-Run Normalization...")
    print("  (mean/std computed from entire run, preserves within-run patterns)")
    print(f"{'='*60}")
    
    X_train = normalize_per_run(X_train, run_ids_train)
    X_val = normalize_per_run(X_val, run_ids_val)
    X_test = normalize_per_run(X_test, run_ids_test)
    
    print(f"Normalized train shape: {X_train.shape}  ({X_train.shape[1]} channels)")
    print(f"Normalized val shape:   {X_val.shape}")
    print(f"Normalized test shape:  {X_test.shape}")
    
    # 5. Create labels (all zeros for unsupervised learning)
    # TODO: Can derive labels from BAKING_SENSOR_STATUS if needed
    y_train = np.zeros(len(X_train), dtype=np.int64)
    y_val = np.zeros(len(X_val), dtype=np.int64)
    y_test = np.zeros(len(X_test), dtype=np.int64)
    
    print(f"\nLabels (all zeros for unsupervised learning):")
    print(f"  Train: {len(y_train)} windows")
    print(f"  Val:   {len(y_val)} windows")
    print(f"  Test:  {len(y_test)} windows")
    
    # 6. Save files
    if not os.path.exists(OUT_PATH):
        os.makedirs(OUT_PATH)
    
    print(f"\n{'='*60}")
    print(f"Saving processed data to {OUT_PATH}...")
    print(f"{'='*60}")
    
    torch.save({
        'samples': torch.from_numpy(X_train).float(),
        'labels': torch.from_numpy(y_train).long(),
        'run_ids': torch.from_numpy(run_ids_train).long()
    }, os.path.join(OUT_PATH, 'train.pt'))
    
    torch.save({
        'samples': torch.from_numpy(X_val).float(),
        'labels': torch.from_numpy(y_val).long(),
        'run_ids': torch.from_numpy(run_ids_val).long()
    }, os.path.join(OUT_PATH, 'val.pt'))
    
    torch.save({
        'samples': torch.from_numpy(X_test).float(),
        'labels': torch.from_numpy(y_test).long(),
        'run_ids': torch.from_numpy(run_ids_test).long()
    }, os.path.join(OUT_PATH, 'test.pt'))
    
    print("✅ Data preprocessing completed!")
    print(f"✅ Saved: {os.path.join(OUT_PATH, 'train.pt')}")
    print(f"✅ Saved: {os.path.join(OUT_PATH, 'val.pt')}")
    print(f"✅ Saved: {os.path.join(OUT_PATH, 'test.pt')}")
    
    # Print summary statistics
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Total files processed: {len(parquet_files)}")
    print(f"Train windows: {len(X_train)} (from {len(train_files)} files)")
    print(f"Val windows:   {len(X_val)} (from {len(val_files)} files)")
    print(f"Test windows:  {len(X_test)} (from {len(test_files)} files)")
    print(f"Feature dimensions: {X_train.shape[1]} sensors (per-run normalized)")
    print(f"Window size: {WIN_SIZE} timesteps")

if __name__ == '__main__':
    main()
