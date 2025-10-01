#!/usr/bin/env python3
# train_hier_cvae.py - Updated to use modular components
import os, argparse

import torch
import torch.nn as nn

# Import modular components
from model import HierCVAE
from data import create_data_loaders, set_seed
from training import train_model, save_checkpoint

# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser(description="Train a hierarchical, state-conditioned CVAE on NMR + cross-PDB ensembles.")
    ap.add_argument("--manifest_train", required=True)
    ap.add_argument("--manifest_val",   required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-5)  # Reduced learning rate for stability
    ap.add_argument("--seed", type=int, default=13)

    # Sampling & inputs
    ap.add_argument("--p_cross", type=float, default=0.5, help="Probability of sampling from cross-PDB pool when available")
    ap.add_argument("--use_seqemb", action="store_true", help="Use ESM per-residue embeddings from H5 if present")

    # Model sizes
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--nlayers", type=int, default=6)
    ap.add_argument("--z_global", type=int, default=64)
    ap.add_argument("--z_local", type=int, default=32)
    ap.add_argument("--state_vocab", type=int, default=3)
    ap.add_argument("--decoder_hidden", type=int, default=256, help="Hidden dimension for decoder")

    # Loss weights
    ap.add_argument("--pair_stride", type=int, default=8)
    ap.add_argument("--w_pair", type=float, default=0.1)
    ap.add_argument("--kl_warmup_epochs", type=int, default=100)
    ap.add_argument("--klw_global", type=float, default=1.0)
    ap.add_argument("--klw_local", type=float, default=0.1)
    ap.add_argument("--w_dihedral", type=float, default=0.05, help="Weight for dihedral consistency loss")
    ap.add_argument("--w_rama", type=float, default=0.01, help="Weight for Ramachandran loss")

    # Runtime
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save", default="checkpoints/hier_cvae.pt")

    args = ap.parse_args()
    set_seed(args.seed)

    # Create data loaders
    tr_dl, va_dl, seqemb_dim = create_data_loaders(
        args.manifest_train, args.manifest_val, 
        batch_size=args.batch_size, p_cross=args.p_cross, 
        use_seqemb=args.use_seqemb, seed=args.seed
    )

    # Model & optimizer
    model = HierCVAE(seqemb_dim, state_vocab=args.state_vocab,
                     d_model=args.d_model, nhead=args.nhead, ff=args.ff, nlayers=args.nlayers,
                     z_g=args.z_global, z_l=args.z_local, equivariant=True,
                     decoder_hidden=args.decoder_hidden, use_dihedrals=True).to(args.device)
    
    # Train the model
    model, loss_history = train_model(model, tr_dl, va_dl, args)

    # Save checkpoint
    save_checkpoint(model, args.save, loss_history=loss_history)
    print(f"Saved checkpoint to {os.path.abspath(args.save)}")

if __name__ == "__main__":
    main()