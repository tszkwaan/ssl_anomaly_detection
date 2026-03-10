import os
import sys
import time

sys.path.append("..")
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# ===== GPU Performance Optimizations =====
# Enable TF32 on A100/Ampere GPUs (3-4x speedup for matmul/conv)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# Let cuDNN auto-tune the best algorithm for current input dimensions
torch.backends.cudnn.benchmark = True

# #region agent log
import json
try:
    log_path = '/Users/chongtszkwan/Downloads/TS-TCC/.cursor/debug.log'
    with open(log_path, 'a') as f:
        log_entry = json.dumps({
            "location": "trainer/trainer.py:12",
            "message": "Checking models/loss.py import",
            "data": {
                "loss_py_exists": os.path.exists("models/loss.py"),
                "cwd": os.getcwd(),
                "sys_path": sys.path[:3]
            },
            "timestamp": int(__import__('time').time() * 1000),
            "runId": "debug_run_1",
            "hypothesisId": "A"
        }) + "\n"
        f.write(log_entry)
except Exception as e:
    pass
# #endregion

from models.loss import NTXentLoss, masked_reconstruction_loss



def Trainer(model, temporal_contr_model, model_optimizer, temp_cont_optimizer, train_dl, valid_dl, test_dl, device, logger, config, experiment_log_dir, training_mode, reconstruction_head=None, recon_optimizer=None, mask_generator=None):
    # Start training
    logger.debug("Training started ....")

    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(model_optimizer, 'min')

    # AMP (Automatic Mixed Precision) for A100/Ampere GPU acceleration
    scaler = GradScaler()
    print(f"🚀 AMP (Mixed Precision) enabled | TF32 enabled | cuDNN benchmark enabled")

    # Calculate total number of epochs and progress
    total_epochs = config.num_epoch
    
    for epoch in range(1, config.num_epoch + 1):
        # Calculate and display epoch progress
        epoch_progress = (epoch / total_epochs) * 100
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{total_epochs} ({epoch_progress:.1f}%)")
        print(f"{'='*60}")
        
        # Train and validate
        train_loss, train_acc = model_train(model, temporal_contr_model, model_optimizer, temp_cont_optimizer, criterion, train_dl, config, device, training_mode, epoch, total_epochs, reconstruction_head, recon_optimizer, mask_generator, scaler=scaler)
        valid_loss, valid_acc, _, _ = model_evaluate(model, temporal_contr_model, valid_dl, device, training_mode)
        if training_mode != 'self_supervised':  # use scheduler in all other modes.
            scheduler.step(valid_loss)

        # Display different information based on training mode
        if training_mode == "self_supervised":
            # In self_supervised mode, accuracy is not applicable (unsupervised learning)
            logger.debug(f'\nEpoch : {epoch}\n'
                         f'Train Loss     : {train_loss:.4f}\t | \tTrain Accuracy     : N/A (Self-Supervised)\n'
                         f'Valid Loss     : {valid_loss:.4f}\t | \tValid Accuracy     : N/A (Self-Supervised)')
            
            # Also print to console
            print(f"Train Loss     : {train_loss:.4f}\t | \tTrain Accuracy     : N/A (Self-Supervised)")
            print(f"Valid Loss     : {valid_loss:.4f}\t | \tValid Accuracy     : N/A (Self-Supervised)")
        else:
            logger.debug(f'\nEpoch : {epoch}\n'
                         f'Train Loss     : {train_loss:.4f}\t | \tTrain Accuracy     : {train_acc:2.4f}\n'
                         f'Valid Loss     : {valid_loss:.4f}\t | \tValid Accuracy     : {valid_acc:2.4f}')
            
            # Also print to console
            print(f"Train Loss     : {train_loss:.4f}\t | \tTrain Accuracy     : {train_acc:2.4f}")
            print(f"Valid Loss     : {valid_loss:.4f}\t | \tValid Accuracy     : {valid_acc:2.4f}")

    os.makedirs(os.path.join(experiment_log_dir, "saved_models"), exist_ok=True)
    chkpoint = {'model_state_dict': model.state_dict(), 'temporal_contr_model_state_dict': temporal_contr_model.state_dict()}
    if reconstruction_head is not None:
        chkpoint['reconstruction_head_state_dict'] = reconstruction_head.state_dict()
    torch.save(chkpoint, os.path.join(experiment_log_dir, "saved_models", f'ckp_last.pt'))

    if training_mode != "self_supervised":  # no need to run the evaluation for self-supervised mode.
        # evaluate on the test set
        logger.debug('\nEvaluate on the Test set:')
        test_loss, test_acc, _, _ = model_evaluate(model, temporal_contr_model, test_dl, device, training_mode)
        logger.debug(f'Test loss      :{test_loss:0.4f}\t | Test Accuracy      : {test_acc:0.4f}')

    logger.debug("\n################## Training is Done! #########################")


def model_train(model, temporal_contr_model, model_optimizer, temp_cont_optimizer, criterion, train_loader, config, device, training_mode, epoch=1, total_epochs=1, reconstruction_head=None, recon_optimizer=None, mask_generator=None, scaler=None):
    total_loss = []
    total_acc = []
    model.train()
    temporal_contr_model.train()
    if reconstruction_head is not None:
        reconstruction_head.train()

    # Calculate total number of batches
    total_batches = len(train_loader)
    
    # Use tqdm to display progress bar
    pbar = tqdm(enumerate(train_loader), total=total_batches, 
                desc=f"Epoch {epoch}/{total_epochs}", 
                leave=False, 
                ncols=100)

    # Initialize profiling variables
    total_data_load_time = 0.0
    total_transfer_time = 0.0
    total_compute_time = 0.0
    profile_batches = min(5, total_batches)  # Profile first 5 batches only

    # Record DataLoader wait time (before loop starts)
    data_load_start = time.time()

    for batch_idx, (data, labels, aug1, aug2) in pbar:
        # 1. Measure data loading time (includes CPU-side augmentation)
        data_load_time = time.time() - data_load_start
        total_data_load_time += data_load_time

        # 2. Measure CPU->GPU transfer time
        transfer_start = time.time()
        data, labels = data.float().to(device), labels.long().to(device)
        aug1, aug2 = aug1.float().to(device), aug2.float().to(device)
        transfer_time = time.time() - transfer_start
        total_transfer_time += transfer_time

        # 3. Measure GPU compute time (Forward + Backward)
        compute_start = time.time()
        
        # optimizer
        model_optimizer.zero_grad()
        temp_cont_optimizer.zero_grad()
        if recon_optimizer is not None:
            recon_optimizer.zero_grad()

        # === AMP autocast: runs forward pass in FP16 for speed ===
        with autocast():
            if training_mode == "self_supervised":
                predictions1, features1 = model(aug1)
                predictions2, features2 = model(aug2)

                # normalize projection feature vectors
                features1 = F.normalize(features1, dim=1)
                features2 = F.normalize(features2, dim=1)

                temp_cont_loss1, temp_cont_lstm_feat1 = temporal_contr_model(features1, features2)
                temp_cont_loss2, temp_cont_lstm_feat2 = temporal_contr_model(features2, features1)

                # normalize projection feature vectors
                zis = temp_cont_lstm_feat1 
                zjs = temp_cont_lstm_feat2 
                
                # Masked Reconstruction (if enabled)
                mask_recon_loss = torch.tensor(0.0, device=device)
                if reconstruction_head is not None and mask_generator is not None:
                    masked_data, mask = mask_generator.apply_mask(data)
                    _, masked_features = model(masked_data)
                    reconstructed = reconstruction_head(masked_features)
                    mask_recon_loss = masked_reconstruction_loss(reconstructed, data, mask)

            else:
                output = model(data)

            # compute loss (inside autocast)
            if training_mode == "self_supervised":
                lambda1 = 1
                lambda2 = 0.7
                lambda3 = config.MaskedRecon.lambda3 if hasattr(config, 'MaskedRecon') else 0.0
                nt_xent_criterion = NTXentLoss(device, config.batch_size, config.Context_Cont.temperature,
                                               config.Context_Cont.use_cosine_similarity)
                loss = (temp_cont_loss1 + temp_cont_loss2) * lambda1 + nt_xent_criterion(zis, zjs) * lambda2 + mask_recon_loss * lambda3
                
            else:  # supervised training or fine tuning
                predictions, features = output
                loss = criterion(predictions, labels)
                total_acc.append(labels.eq(predictions.detach().argmax(dim=1)).float().mean())

        # Check if loss is NaN or Inf
        if torch.isnan(loss) or torch.isinf(loss):
            pbar.write(f"Warning: NaN/Inf loss detected at batch {batch_idx}, skipping this batch")
            continue

        total_loss.append(loss.item())
        
        # === AMP scaled backward pass ===
        if scaler is not None:
            scaler.scale(loss).backward()
            # Gradient clipping (must unscale first for AMP)
            scaler.unscale_(model_optimizer)
            scaler.unscale_(temp_cont_optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(temporal_contr_model.parameters(), max_norm=1.0)
            if reconstruction_head is not None:
                if recon_optimizer is not None:
                    scaler.unscale_(recon_optimizer)
                torch.nn.utils.clip_grad_norm_(reconstruction_head.parameters(), max_norm=1.0)
            scaler.step(model_optimizer)
            scaler.step(temp_cont_optimizer)
            if recon_optimizer is not None:
                scaler.step(recon_optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(temporal_contr_model.parameters(), max_norm=1.0)
            if reconstruction_head is not None:
                torch.nn.utils.clip_grad_norm_(reconstruction_head.parameters(), max_norm=1.0)
            model_optimizer.step()
            temp_cont_optimizer.step()
            if recon_optimizer is not None:
                recon_optimizer.step()
        
        compute_time = time.time() - compute_start
        total_compute_time += compute_time

        # Print profiling diagnostics for first few batches
        if batch_idx < profile_batches:
            total_batch_time = data_load_time + transfer_time + compute_time
            if total_batch_time > 0:
                print(f"\n{'='*60}")
                print(f"Batch {batch_idx} Performance Breakdown:")
                print(f"  📦 DataLoader time:    {data_load_time:.3f}s ({data_load_time/total_batch_time*100:.1f}%)")
                print(f"  🚚 CPU->GPU transfer:  {transfer_time:.3f}s ({transfer_time/total_batch_time*100:.1f}%)")
                print(f"  🧠 GPU compute (AMP):  {compute_time:.3f}s ({compute_time/total_batch_time*100:.1f}%)")
                print(f"  ⏱️  Total:             {total_batch_time:.3f}s")
                print(f"{'='*60}")
        
        # Reset timer for next batch's DataLoader measurement
        data_load_start = time.time()
        
        # Update progress bar to show current loss and average loss
        current_loss = loss.item()
        batch_progress = ((batch_idx + 1) / total_batches) * 100
        avg_loss = sum(total_loss) / len(total_loss) if total_loss else 0.0
        pbar.set_postfix({
            'Loss': f'{current_loss:.4f}',
            'Avg Loss': f'{avg_loss:.4f}',
            'Batch': f'{batch_idx+1}/{total_batches} ({batch_progress:.1f}%)'
        })

    pbar.close()
    
    # Print average profiling stats for first N batches
    if profile_batches > 0:
        avg_data_load = total_data_load_time / profile_batches
        avg_transfer = total_transfer_time / profile_batches
        avg_compute = total_compute_time / profile_batches
        avg_total = avg_data_load + avg_transfer + avg_compute
        
        if avg_total > 0:
            print(f"\n{'='*60}")
            print(f"📊 Average Performance (first {profile_batches} batches):")
            print(f"  📦 Avg DataLoader:    {avg_data_load:.3f}s ({avg_data_load/avg_total*100:.1f}%)")
            print(f"  🚚 Avg CPU->GPU:      {avg_transfer:.3f}s ({avg_transfer/avg_total*100:.1f}%)")
            print(f"  🧠 Avg GPU compute:   {avg_compute:.3f}s ({avg_compute/avg_total*100:.1f}%)")
            print(f"  ⏱️  Avg total:        {avg_total:.3f}s")
            print(f"{'='*60}\n")
    
    total_loss = torch.tensor(total_loss).mean()

    if training_mode == "self_supervised":
        total_acc = 0
    else:
        total_acc = torch.tensor(total_acc).mean()
    return total_loss, total_acc


def model_evaluate(model, temporal_contr_model, test_dl, device, training_mode):
    model.eval()
    temporal_contr_model.eval()

    total_loss = []
    total_acc = []

    criterion = nn.CrossEntropyLoss()
    outs = np.array([])
    trgs = np.array([])

    with torch.no_grad():
        for data, labels, _, _ in test_dl:
            data, labels = data.float().to(device), labels.long().to(device)

            if training_mode == "self_supervised":
                pass
            else:
                output = model(data)

            # compute loss
            if training_mode != "self_supervised":
                predictions, features = output
                loss = criterion(predictions, labels)
                total_acc.append(labels.eq(predictions.detach().argmax(dim=1)).float().mean())
                total_loss.append(loss.item())

            if training_mode != "self_supervised":
                pred = predictions.max(1, keepdim=True)[1]  # get the index of the max log-probability
                outs = np.append(outs, pred.cpu().numpy())
                trgs = np.append(trgs, labels.data.cpu().numpy())

    if training_mode != "self_supervised":
        total_loss = torch.tensor(total_loss).mean()  # average loss
    else:
        total_loss = 0
    if training_mode == "self_supervised":
        total_acc = 0
        return total_loss, total_acc, [], []
    else:
        total_acc = torch.tensor(total_acc).mean()  # average acc
    return total_loss, total_acc, outs, trgs
