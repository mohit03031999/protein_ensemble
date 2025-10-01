#!/usr/bin/env python3
"""
Training Module
Contains training utilities and functions for the protein VAE model.
"""

import torch
import torch.nn as nn
from typing import Dict, Any

from losses import compute_total_loss


def run_epoch(model, loader, opt, device, klw_g, klw_l, w_pair, pair_stride,
              train=True, w_dihedral=0.1, w_rama=0.01, epoch=1):
    """
    Run one training or validation epoch.
    
    Args:
        model: HierCVAE model
        loader: DataLoader
        opt: Optimizer (only used if train=True)
        device: torch device
        klw_g, klw_l: KL loss weights
        w_pair: pair distance loss weight
        pair_stride: stride for pair distance loss
        train: whether to train or validate
        w_dihedral: dihedral loss weight
        w_rama: ramachandran loss weight
        epoch: current epoch number
        
    Returns:
        dict with loss statistics
    """
    if train: 
        model.train()
    else:     
        model.eval()
    
    tot = tot_rec = tot_pair = tot_kg = tot_kl = tot_dih = tot_rama = 0.0
    n = 0
    
    for coords, mask, states, seqemb, dihedrals, lengths, _ in loader:
        coords = coords.to(device)     # [B,L,3]
        mask   = mask.to(device)       # [B,L]
        states = states.to(device)     # [B]
        dihedrals = dihedrals.to(device)  # [B,L,6]
        if seqemb is not None: 
            seqemb = seqemb.to(device)

        with torch.set_grad_enabled(train):
            # Forward pass
            pred_coords, mu_g, lv_g, mu_l, lv_l = model(seqemb, coords, dihedrals, mask, states)

            # Compute all losses
            loss_dict = compute_total_loss(
                pred_coords, coords, mask, mu_g, lv_g, mu_l, lv_l,
                dihedrals, klw_g, klw_l, w_pair, pair_stride,
                w_dihedral, w_rama
            )
            
            loss = loss_dict['total']

            # Print detailed loss info
            with torch.no_grad():
                rmsd = torch.sqrt(loss_dict['reconstruction'])
                print(f"RMSD: {rmsd:.2f} Å | dih_cons: {loss_dict['dihedral_consistency']:.4f} | "
                      f"omega: {loss_dict['omega_trans']:.4f} | Rama: {loss_dict['ramachandran']:.4f}")

            if train:
                opt.zero_grad()
                loss.backward()
                # More aggressive gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

        # Accumulate statistics
        bs = coords.size(0)
        tot      += loss.item() * bs
        tot_rec  += loss_dict['reconstruction'].item() * bs
        tot_pair += loss_dict['pair_distance'].item() * bs
        tot_kg   += loss_dict['kl_global'].item() * bs
        tot_kl   += loss_dict['kl_local'].item() * bs
        tot_dih  += loss_dict['dihedral_total'].item() * bs
        tot_rama += loss_dict['ramachandran'].item() * bs
        n += bs

    if n == 0:
        print("Warning: No valid batches processed in epoch")
        return dict(loss=float('inf'), rec=float('inf'), pair=float('inf'),
                    klg=float('inf'), kll=float('inf'), dihedral=float('inf'), rama=float('inf'))
    
    return dict(
        loss=tot/n, 
        rec=tot_rec/n, 
        pair=tot_pair/n, 
        klg=tot_kg/n, 
        kll=tot_kl/n,
        dihedral=tot_dih/n, 
        rama=tot_rama/n
    )


def train_model(model, train_loader, val_loader, args):
    """
    Train the model for multiple epochs.
    
    Args:
        model: HierCVAE model
        train_loader: training DataLoader
        val_loader: validation DataLoader
        args: training arguments
        
    Returns:
        tuple: (model, loss_history)
    """
    device = args.device
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    loss_history = {
        'train': {'loss': [], 'rec': [], 'pair': [], 'klg': [], 'kll': [], 'dihedral': [], 'rama': []},
        'val': {'loss': [], 'rec': [], 'pair': [], 'klg': [], 'kll': [], 'dihedral': [], 'rama': []}
    }
    
    for epoch in range(1, args.epochs + 1):
        # KL warmup schedule (0 -> target over kl_warmup_epochs)
        warm_frac = min(1.0, epoch / max(1, args.kl_warmup_epochs))
        klw_g = warm_frac * args.klw_global
        klw_l = warm_frac * args.klw_local

        # Training epoch
        tr = run_epoch(
            model, train_loader, opt, device, klw_g, klw_l, 
            args.w_pair, args.pair_stride, train=True, 
            w_dihedral=args.w_dihedral, w_rama=args.w_rama, epoch=epoch
        )
        
        # Validation epoch
        va = run_epoch(
            model, val_loader, opt, device, 
            klw_g=1.0*args.klw_global, klw_l=1.0*args.klw_local,
            w_pair=args.w_pair, pair_stride=args.pair_stride, train=False,
            w_dihedral=args.w_dihedral, w_rama=args.w_rama, epoch=epoch
        )

        # Store loss history
        for key in loss_history['train']:
            loss_history['train'][key].append(tr[key])
            loss_history['val'][key].append(va[key])

        # Print epoch summary
        print(f"Epoch {epoch:03d} | "
              f"train: loss {tr['loss']:.4f} rec {tr['rec']:.4f} pair {tr['pair']:.4f} "
              f"klg {tr['klg']:.4f} kll {tr['kll']:.4f} dih {tr.get('dihedral', 0):.4f} rama {tr.get('rama', 0):.4f} | "
              f"val:   loss {va['loss']:.4f} rec {va['rec']:.4f} pair {va['pair']:.4f} "
              f"klg {va['klg']:.4f} kll {va['kll']:.4f} dih {va.get('dihedral', 0):.4f} rama {va.get('rama', 0):.4f}")

    return model, loss_history


def save_checkpoint(model, path, epoch=None, loss_history=None):
    """Save model checkpoint."""
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'epoch': epoch,
        'loss_history': loss_history
    }
    torch.save(checkpoint, path)
    print(f"Saved checkpoint to {path}")


def load_checkpoint(model, path, device='cpu'):
    """Load model checkpoint."""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    epoch = checkpoint.get('epoch', None)
    loss_history = checkpoint.get('loss_history', None)
    return model, epoch, loss_history
