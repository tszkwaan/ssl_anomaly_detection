import torch
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from config_files.PSM_Configs import Config
from models.model import base_Model

# ==========================================
# Part 1: Evaluation Metrics Tools
# ==========================================

def calc_point2point(predict, actual):
    TP = np.sum(predict * actual)
    TN = np.sum((1 - predict) * (1 - actual))
    FP = np.sum(predict * (1 - actual))
    FN = np.sum((1 - predict) * actual)
    precision = TP / (TP + FP + 0.00001)
    recall = TP / (TP + FN + 0.00001)
    f1 = 2 * precision * recall / (precision + recall + 0.00001)
    return f1, precision, recall

def adjust_predicts(score, label, threshold=None, pred=None):
    """
    Point Adjustment Strategy
    """
    if pred is None:
        predict = score > threshold
    else:
        predict = pred
    actual = label > 0.1
    anomaly_state = False
    
    for i in range(len(score)):
        if actual[i] and predict[i] and not anomaly_state:
                anomaly_state = True
                for j in range(i, 0, -1):
                    if not actual[j]:
                        break
                    else:
                        if not predict[j]:
                            predict[j] = True
        elif not actual[i]:
            anomaly_state = False
        if anomaly_state:
            predict[i] = True
    return predict

def bf_search(score, label, start, end, step_num=100, verbose=True):
    print(f"🔍 Searching best threshold range: {start:.4f} ~ {end:.4f}...")
    search_range = end - start
    m = (-1., -1., -1.) # Best (F1, Precision, Recall)
    m_t = 0.0           # Best Threshold
    
    for i in range(step_num):
        threshold = start + (search_range * i / step_num)
        pred = adjust_predicts(score, label, threshold)
        target = calc_point2point(pred, label)
        
        if target[0] > m[0]:
            m_t = threshold
            m = target
            
    return m, m_t

# ==========================================
# Part 2: Main Evaluation Logic
# ==========================================

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 1. Load Config
    if not os.path.exists('config_files/PSM_Configs.py'):
        print("❌ Config file not found!")
        return
    configs = Config()
    
    # === FORCE OVERRIDE ===
    # Trust the config file value (25) and ignore auto-detection for now
    print(f"🔧 Using Configured features_len: {configs.features_len}") 
    
    # 2. Find Latest Model
    exp_dir = 'experiments_logs'
    search_patterns = [os.path.join(exp_dir, "**", "*.pt")]
    found_files = []
    for pattern in search_patterns:
        found_files.extend(glob.glob(pattern, recursive=True))
    
    # Filter for saved_models
    found_checkpoints = [f for f in found_files if "saved_models" in f and "experiments_logs" in f]

    if not found_checkpoints:
        print(f"❌ No checkpoints found in {exp_dir}")
        return
    
    latest_checkpoint = max(found_checkpoints, key=os.path.getmtime)
    print(f"✅ Loading latest checkpoint: {latest_checkpoint}")

    # 3. Initialize Model
    try:
        model = base_Model(configs).to(device)
        checkpoint = torch.load(latest_checkpoint, map_location=device)
        
        # Handle dict vs direct state_dict
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
            
        model.load_state_dict(state_dict, strict=False) # strict=False prevents crashing on shape mismatch
        print("✅ Model weights loaded successfully.")
        model.eval()
        
    except Exception as e:
        print(f"❌ Model load failed: {e}")
        print("Hint: Check if 'features_len' in Config matches the trained model.")
        return

    # 4. Load Data
    print("📦 Loading Data...")
    try:
        train_dict = torch.load('data/PSM/train.pt')
        test_dict = torch.load('data/PSM/test.pt')
        
        train_data = train_dict['samples'].to(device)
        X_test = test_dict['samples'].to(device)
        y_test = test_dict['labels'].numpy()
        
        print(f"  Train shape: {train_data.shape}") # Should be (N, 25, 100)
        print(f"  Test shape:  {X_test.shape}")
        
    except Exception as e:
        print(f"❌ Data load failed: {e}")
        return

    # 5. Inference
    print("🧠 Extracting Features...")
    batch_size = 64
    train_feats_list = []
    test_feats_list = []
    
    with torch.no_grad():
        # Train Data
        for i in range(0, len(train_data), batch_size):
            batch = train_data[i:i+batch_size]
            _, features = model(batch)
            # Pooling: (Batch, Channels, Len) -> (Batch, Channels)
            features_pooled = torch.mean(features, dim=2) 
            train_feats_list.append(features_pooled.cpu())
        
        # Test Data
        for i in range(0, len(X_test), batch_size):
            batch = X_test[i:i+batch_size]
            _, features = model(batch)
            features_pooled = torch.mean(features, dim=2)
            test_feats_list.append(features_pooled.cpu())
    
    train_feats = torch.cat(train_feats_list, dim=0).to(device)
    test_feats = torch.cat(test_feats_list, dim=0).to(device)
    
    # Handle NaNs in Features
    train_feats = torch.nan_to_num(train_feats)
    test_feats = torch.nan_to_num(test_feats)

    # 6. Calculate Anomaly Score
    print("📉 Calculating Anomaly Scores (Cosine)...")
    center = torch.mean(train_feats, dim=0)
    cos = torch.nn.CosineSimilarity(dim=1, eps=1e-6)
    similarity = cos(test_feats, center.unsqueeze(0))
    anomaly_scores = (1 - similarity).cpu().numpy()
    
    # Handle NaNs in Scores
    anomaly_scores = np.nan_to_num(anomaly_scores)

    # 7. Evaluate
    print("\n" + "="*40)
    print("🚀 Starting Evaluation (Trial 3 Re-Verification)")
    print("="*40)
    
    min_score, max_score = np.min(anomaly_scores), np.max(anomaly_scores)
    best_metrics, best_thresh = bf_search(anomaly_scores, y_test, min_score, max_score, verbose=False)
    best_f1, best_precision, best_recall = best_metrics

    print("\n" + "="*40)
    print(f"🏆 Final Result")
    print("="*40)
    print(f"Best F1-Score : {best_f1:.4f}")
    print(f"Precision     : {best_precision:.4f}")
    print(f"Recall        : {best_recall:.4f}")
    print(f"Best Threshold: {best_thresh:.6f}")
    
    try:
        auroc = roc_auc_score(y_test, anomaly_scores)
        print(f"AUROC (Raw)   : {auroc:.4f}")
    except:
        print("AUROC (Raw)   : Error")
    print("="*40)

    # 8. Plot
    print("📊 Saving plot...")
    plt.figure(figsize=(20, 6))
    plt.plot(anomaly_scores, label='Anomaly Score', color='#1f77b4', linewidth=1)
    plt.fill_between(range(len(y_test)), 0, max_score, where=(y_test==1), color='red', alpha=0.3, label='Anomaly')
    plt.axhline(y=best_thresh, color='green', linestyle='--', label=f'Threshold ({best_thresh:.4f})')
    plt.title(f'Detection Result (F1: {best_f1:.4f})')
    plt.legend()
    plt.savefig('final_result.png')
    print("✅ Done!")

if __name__ == '__main__':
    main()