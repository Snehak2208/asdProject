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
        
        # 3. Compute Loss
        loss, reg_loss, cf_loss, corr_loss = criterion(
            pred_ados, ados_targets, P_AB, P_AB_cross, P_AB_shift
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
    
    with torch.no_grad():
        for batch in dataloader:
            child_feats = batch['child_features'].to(device)
            therapist_feats = batch['therapist_features'].to(device)
            ados_targets = batch['ados_score'].to(device)
            
            # Predict ADOS-2
            pred_ados, _, _ = model(child_feats, therapist_feats)
            
            all_preds.extend(pred_ados.cpu().numpy())
            all_targets.extend(ados_targets.cpu().numpy())
            
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    mse = np.mean((all_preds - all_targets) ** 2)
    mae = np.mean(np.abs(all_preds - all_targets))
    r_corr = compute_pearson_correlation(all_preds, all_targets)
    
    return mse, mae, r_corr, all_preds, all_targets

def main():
    parser = argparse.ArgumentParser(description="Train C-ERCT on MMASD")
    parser.head = "Training C-ERCT"
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to configuration yaml')
    parser.add_argument('--quick-test', action='store_true', help='If set, runs a quick validation test on 1 fold, 2 epochs')
    args = parser.parse_args()
    
    # Load configuration
    cfg = load_config(args.config)
    
    zip_path = cfg['data']['zip_path']
    ados_path = cfg['data']['ados_path']
    seq_len = cfg['data']['seq_len']
    num_folds = cfg['data']['num_folds']
    
    device = torch.device(cfg['training']['device'] if torch.cuda.is_available() and cfg['training']['device'] == 'cuda' else 'cpu')
    print(f"Using device: {device}")
    
    # Create checkpoints directory
    os.makedirs(cfg['training']['save_dir'], exist_ok=True)
    
    # 1. Obtain Leave-Subjects-Out splits
    splits = get_lso_cross_val_splits(zip_path, ados_path, seq_len=seq_len, num_folds=num_folds)
    print(f"Total Leave-Subjects-Out folds constructed: {len(splits)}")
    
    fold_metrics = []
    
    # If quick-test is set, we only run 1 fold and 2 epochs to verify the code
    epochs = 2 if args.quick_test else cfg['training']['epochs']
    folds_to_run = 1 if args.quick_test else num_folds
    
    for fold_idx in range(folds_to_run):
        train_subjects, val_subjects = splits[fold_idx]
        print(f"\n==================== Fold {fold_idx + 1} / {num_folds} ====================")
        print(f"Train subjects ({len(train_subjects)}): {train_subjects[:10]}...")
        print(f"Val subjects ({len(val_subjects)}): {val_subjects}")
        
        # 2. Instantiate datasets
        limit = 10 if args.quick_test else None
        print("Initializing Train Dataset...")
        train_dataset = MMASDDataset(zip_path, ados_path, seq_len=seq_len, target_subjects=train_subjects, mode='train', limit=limit)
        print("Initializing Val Dataset...")
        val_dataset = MMASDDataset(zip_path, ados_path, seq_len=seq_len, target_subjects=val_subjects, mode='val', limit=limit)
        
        batch_size = 4 if args.quick_test else cfg['training']['batch_size']
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
        
        # 3. Instantiate model
        # Input features is J * 12 (71 joints * 12 features)
        in_features = cfg['data']['num_joints'] * 12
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
        
        best_val_mse = float('inf')
        best_metrics = {}
        
        # 5. Training loop
        for epoch in range(epochs):
            train_loss, reg_l, cf_l, corr_l = train_one_epoch(model, train_loader, optimizer, criterion, device)
            scheduler.step()
            val_mse, val_mae, val_corr, _, _ = evaluate(model, val_loader, device)
            
            print(f"Epoch {epoch+1:02d}/{epochs:02d} | "
                  f"Train Loss: {train_loss:.4f} (Reg: {reg_l:.4f}, CF: {cf_l:.4f}, Corr: {corr_l:.4f}) | "
                  f"Val MSE: {val_mse:.4f} | Val MAE: {val_mae:.4f} | Val Corr: {val_corr:.4f}")
            
            # Save checkpoint if it improves validation MSE
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_metrics = {
                    'val_mse': val_mse,
                    'val_mae': val_mae,
                    'val_corr': val_corr
                }
                checkpoint_path = os.path.join(
                    cfg['training']['save_dir'], 
                    f"cerct_net_fold{fold_idx + 1}_best.pt"
                )
                torch.save({
                    'fold': fold_idx,
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_mse': val_mse,
                    'val_mae': val_mae,
                    'val_corr': val_corr
                }, checkpoint_path)
                
        print(f"Fold {fold_idx + 1} Best Val MSE: {best_metrics['val_mse']:.4f} | MAE: {best_metrics['val_mae']:.4f} | Corr: {best_metrics['val_corr']:.4f}")
        fold_metrics.append(best_metrics)
        
    # Print final cross-validation results
    print("\n==================== Final Cross-Validation Summary ====================")
    mses = [m['val_mse'] for m in fold_metrics]
    maes = [m['val_mae'] for m in fold_metrics]
    corrs = [m['val_corr'] for m in fold_metrics]
    
    print(f"Mean MSE: {np.mean(mses):.4f} +/- {np.std(mses):.4f}")
    print(f"Mean MAE: {np.mean(maes):.4f} +/- {np.std(maes):.4f}")
    print(f"Mean Pearson Correlation: {np.mean(corrs):.4f} +/- {np.std(corrs):.4f}")

if __name__ == '__main__':
    main()
