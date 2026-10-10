import os
import argparse
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from scipy.stats import pearsonr

from data.dataset import MMASDDataset, get_lso_cross_val_splits
from models.cerct_net import CERCTNet
from models.losses import CERCTLoss

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def compute_pearson_correlation(preds, targets):
    """
    Computes Pearson Correlation. Handles edge cases like zero variance.
    """
    if len(preds) < 2:
        return 0.0
    preds_np = np.array(preds)
    targets_np = np.array(targets)
    if np.std(preds_np) == 0 or np.std(targets_np) == 0:
        return 0.0
    r, _ = pearsonr(preds_np, targets_np)
    return r if not np.isnan(r) else 0.0

def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    epoch_loss = 0.0
    epoch_reg_loss = 0.0
    epoch_cf_loss = 0.0
    epoch_corr_loss = 0.0
    
    for batch in dataloader:
        child_feats = batch['child_features'].to(device)
        therapist_feats = batch['therapist_features'].to(device)
        ados_targets = batch['ados_score'].to(device)
        
        optimizer.zero_grad()
        
        # 1. Forward Pass (True representations and True plans)
        Z_child, Z_therapist = model.forward_representations(child_feats, therapist_feats)
        P_AB, P_BA, C_AB, C_base = model.forward_transport(Z_child, Z_therapist)
        
        # Extract markers and predict ADOS using Hybrid representation
        markers = model._extract_markers(P_AB, P_BA, C_base)
        pred_ados = model.predict_ados(markers, Z_child, Z_therapist)
        
        # 2. Counterfactual Pairings
        # Cross-session counterfactual: roll child representations across the batch dimension
        Z_child_cross = torch.roll(Z_child, shifts=1, dims=0)
        P_AB_cross, _, _ = model.ot_A_to_B(Z_therapist, Z_child_cross)
        
        # Time-shifted counterfactual: shift child representations along the time dimension
        Z_child_shift = torch.roll(Z_child, shifts=30, dims=1)
        P_AB_shift, _, _ = model.ot_A_to_B(Z_therapist, Z_child_shift)
        
        # 3. Compute Loss (includes cross-session, time-shifted, and role-reversed counterfactuals)
        loss, reg_loss, cf_loss, corr_loss = criterion(
            pred_ados, ados_targets, P_AB, P_AB_cross, P_AB_shift, P_cf_rev=P_BA
        )
        
        # 4. Backward Pass & Optimization
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item() * child_feats.size(0)
        epoch_reg_loss += reg_loss.item() * child_feats.size(0)
        epoch_cf_loss += cf_loss.item() * child_feats.size(0)
        epoch_corr_loss += corr_loss.item() * child_feats.size(0)
        
    n_samples = len(dataloader.dataset)
    return (epoch_loss / n_samples, 
            epoch_reg_loss / n_samples, 
            epoch_cf_loss / n_samples, 
            epoch_corr_loss / n_samples)

def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_targets = []
    all_subjects = []
    
    with torch.no_grad():
        for batch in dataloader:
            child_feats = batch['child_features'].to(device)
            therapist_feats = batch['therapist_features'].to(device)
            ados_targets = batch['ados_score'].to(device)
            subject_ids = batch['subject_id']
            
            # Predict ADOS-2
            pred_ados, _, _ = model(child_feats, therapist_feats)
            
            all_preds.extend(pred_ados.cpu().numpy().tolist())
            all_targets.extend(ados_targets.cpu().numpy().tolist())
            all_subjects.extend(subject_ids)
            
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    # Clip-level metrics
    clip_mse = float(np.mean((all_preds - all_targets) ** 2))
    clip_mae = float(np.mean(np.abs(all_preds - all_targets)))
    clip_r = compute_pearson_correlation(all_preds, all_targets)
    
    # Subject-level metrics (average clip predictions per subject)
    subj_preds_dict = {}
    subj_targets_dict = {}
    for pred, target, subj in zip(all_preds, all_targets, all_subjects):
        if subj not in subj_preds_dict:
            subj_preds_dict[subj] = []
            subj_targets_dict[subj] = []
        subj_preds_dict[subj].append(pred)
        subj_targets_dict[subj].append(target)
        
    subj_preds = np.array([np.mean(v) for v in subj_preds_dict.values()])
    subj_targets = np.array([np.mean(v) for v in subj_targets_dict.values()])
    
    subj_mse = float(np.mean((subj_preds - subj_targets) ** 2))
    subj_mae = float(np.mean(np.abs(subj_preds - subj_targets)))
    subj_r = compute_pearson_correlation(subj_preds, subj_targets)
    
    metrics = {
        'clip_mse': clip_mse,
        'clip_mae': clip_mae,
        'clip_corr': clip_r,
        'subj_mse': subj_mse,
        'subj_mae': subj_mae,
        'subj_corr': subj_r
    }
    
    return metrics, all_preds, all_targets

def main():
    parser = argparse.ArgumentParser(description="Train C-ERCT on MMASD")
    parser.head = "Training C-ERCT"
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to configuration yaml')
    parser.add_argument('--quick-test', action='store_true', help='If set, runs a quick validation test on 1 fold, 2 epochs')
    parser.add_argument('--epochs', type=int, default=None, help='Override number of training epochs')
    parser.add_argument('--limit', type=int, default=None, help='Limit number of clips loaded per dataset (for faster testing)')
    parser.add_argument('--folds', type=int, default=None, help='Override number of folds to run (e.g. 1)')
    args = parser.parse_args()
    
    # Load configuration
    cfg = load_config(args.config)
    
    zip_path_3d = cfg['data'].get('zip_path_3d', cfg['data'].get('zip_path'))
    zip_path_2d = cfg['data'].get('zip_path_2d')
    flow_csv_path = cfg['data'].get('flow_csv_path')
    ados_path = cfg['data']['ados_path']
    target_column = cfg['data'].get('target_column', 'comparison_score')
    multimodal = cfg['data'].get('multimodal', True)
    seq_len = cfg['data']['seq_len']
    num_folds = cfg['data']['num_folds']
    
    device = torch.device(cfg['training']['device'] if torch.cuda.is_available() and cfg['training']['device'] == 'cuda' else 'cpu')
    print(f"Using device: {device}")
    print(f"Target Scale: {target_column} | Multimodal: {multimodal}")
    
    # Create checkpoints directory
    os.makedirs(cfg['training']['save_dir'], exist_ok=True)
    
    # 1. Obtain Leave-Subjects-Out splits
    splits = get_lso_cross_val_splits(zip_path_3d=zip_path_3d, ados_path=ados_path, seq_len=seq_len, num_folds=num_folds)
    print(f"Total Leave-Subjects-Out folds constructed: {len(splits)}")
    
    fold_metrics = []
    
    # Determine epochs, folds, and limit
    if args.quick_test:
        epochs = 2
        folds_to_run = 1
        limit = 10
    else:
        epochs = args.epochs if args.epochs is not None else cfg['training']['epochs']
        folds_to_run = args.folds if args.folds is not None else num_folds
        limit = args.limit
    
    for fold_idx in range(folds_to_run):
        train_subjects, val_subjects = splits[fold_idx]
        print(f"\n==================== Fold {fold_idx + 1} / {num_folds} ====================")
        print(f"Train subjects ({len(train_subjects)}): {train_subjects[:10]}...")
        print(f"Val subjects ({len(val_subjects)}): {val_subjects}")
        
        # 2. Instantiate datasets
        print("Initializing Train Dataset...")
        train_dataset = MMASDDataset(
            zip_path_3d=zip_path_3d,
            zip_path_2d=zip_path_2d,
            flow_csv_path=flow_csv_path,
            ados_path=ados_path,
            target_column=target_column,
            multimodal=multimodal,
            seq_len=seq_len,
            target_subjects=train_subjects,
            mode='train',
            limit=limit
        )
        print("Initializing Val Dataset...")
        val_dataset = MMASDDataset(
            zip_path_3d=zip_path_3d,
            zip_path_2d=zip_path_2d,
            flow_csv_path=flow_csv_path,
            ados_path=ados_path,
            target_column=target_column,
            multimodal=multimodal,
            seq_len=seq_len,
            target_subjects=val_subjects,
            mode='val',
            limit=limit
        )
        
        batch_size = 4 if args.quick_test else cfg['training']['batch_size']
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
        
        # 3. Instantiate model
        # Infer in_features dynamically from dataset item
        in_features = train_dataset[0]['child_features'].shape[-1]
        print(f"Detected input feature dimensions per frame: {in_features}")
        
        model = CERCTNet(
            in_features=in_features,
            latent_dim=cfg['model']['tcn']['latent_dim'],
            channels=cfg['model']['tcn']['channels'],
            kernel_size=cfg['model']['tcn']['kernel_size'],
            dropout=cfg['model']['tcn']['dropout'],
            epsilon=cfg['model']['transport']['epsilon'],
            num_iters=cfg['model']['transport']['num_iters'],
            tau_min=cfg['model']['transport']['tau_min'],
            tau_max=cfg['model']['transport']['tau_max'],
            null_cost=cfg['model']['transport']['null_cost']
        ).to(device)
        
        # 4. Optimizer, scheduler, and loss criterion
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['training']['lr'], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        criterion = CERCTLoss(
            huber_delta=cfg['training']['huber_delta'],
            cf_weight=cfg['training']['cf_weight'],
            corr_weight=cfg['training'].get('corr_weight', 1.0)
        )
        
        best_val_subj_r = -float('inf')
        best_metrics = {}
        
        # 5. Training loop
        for epoch in range(epochs):
            train_loss, reg_l, cf_l, corr_l = train_one_epoch(model, train_loader, optimizer, criterion, device)
            scheduler.step()
            val_metrics, _, _ = evaluate(model, val_loader, device)
            
            print(f"Epoch {epoch+1:02d}/{epochs:02d} | "
                  f"Train Loss: {train_loss:.4f} (Reg: {reg_l:.4f}, CF: {cf_l:.4f}, Corr: {corr_l:.4f}) | "
                  f"Clip MAE: {val_metrics['clip_mae']:.4f}, Corr: {val_metrics['clip_corr']:.4f} | "
                  f"Subject MAE: {val_metrics['subj_mae']:.4f}, Corr: {val_metrics['subj_corr']:.4f}")
            
            # Track best model by Subject-Level Pearson Correlation (primary benchmark)
            if val_metrics['subj_corr'] > best_val_subj_r:
                best_val_subj_r = val_metrics['subj_corr']
                best_metrics = val_metrics
                checkpoint_path = os.path.join(
                    cfg['training']['save_dir'], 
                    f"cerct_net_fold{fold_idx + 1}_best.pt"
                )
                torch.save({
                    'fold': fold_idx,
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'metrics': best_metrics
                }, checkpoint_path)
                
        print(f"Fold {fold_idx + 1} Best Subject Corr: {best_metrics['subj_corr']:.4f} | Subject MAE: {best_metrics['subj_mae']:.4f}")
        fold_metrics.append(best_metrics)
        
    # Print final cross-validation results
    print("\n==================== Final Cross-Validation Summary ====================")
    clip_maes = [m['clip_mae'] for m in fold_metrics]
    clip_corrs = [m['clip_corr'] for m in fold_metrics]
    subj_maes = [m['subj_mae'] for m in fold_metrics]
    subj_corrs = [m['subj_corr'] for m in fold_metrics]
    
    print(f"Clip-Level Mean MAE: {np.mean(clip_maes):.4f} +/- {np.std(clip_maes):.4f}")
    print(f"Clip-Level Mean Pearson Correlation (r): {np.mean(clip_corrs):.4f} +/- {np.std(clip_corrs):.4f}")
    print(f"Subject-Level Mean MAE: {np.mean(subj_maes):.4f} +/- {np.std(subj_maes):.4f}")
    print(f"Subject-Level Mean Pearson Correlation (r): {np.mean(subj_corrs):.4f} +/- {np.std(subj_corrs):.4f}")

if __name__ == '__main__':
    main()

