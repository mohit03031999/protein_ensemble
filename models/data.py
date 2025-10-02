#!/usr/bin/env python3
"""
Data Module
Contains dataset classes and data loading utilities for the protein VAE model.
"""

import os
import csv
import json
import random
from typing import List, Tuple, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def state_to_id(state: str) -> int:
    """Map metadata 'state' to {0:nmr, 1:apo, 2:holo}."""
    if not state:
        return 0
    s = str(state).lower()
    if s.startswith("holo"):
        return 2
    if s.startswith("apo"):
        return 1
    return 0


class EnsembleDataset(Dataset):
    """
    Each item = one conformer:
      coords [L,3], mask [L], state_id int, optional seq_emb [L,D]
    Drawn from union of NMR pool (label 'nmr') and cross-PDB pool (apo/holo).
    """
    def __init__(self, manifest_csv: str, p_cross: float = 0.5, use_seqemb: bool = False, seed: int = 13):
        self.use_seqemb = use_seqemb
        self.entries = []   # list of dicts, one per chain/h5 file
        self.rng = random.Random(seed)
        self._dih_cache = {}  # (h5_path, group) -> (phi, psi, omega) arrays or None

        with open(manifest_csv, "r") as f:
            for row in csv.DictReader(f):
                h5 = row["h5_path"].strip()
                if not os.path.exists(h5):
                    continue

                with h5py.File(h5, "r") as fh:
                    # ---- NMR/root pool
                    ca = fh["coords_ca"][:]       # [K, L, 3]
                    mk = fh["mask_ca"][:]         # [K, L]
                    # keep the conformer index k inside the tuple
                    N_pool = [(k, ca[k], mk[k], 0) for k in range(ca.shape[0]) if mk[k].sum() > 0]

                    # ---- Cross-PDB pool
                    X_pool = []
                    if "crosspdb" in fh:
                        x_ca = fh["crosspdb/coords_ca"][:]       # [K2, L, 3]
                        x_mk = fh["crosspdb/mask_ca"][:]         # [K2, L]
                        meta_raw = fh["crosspdb/meta_json"][:]
                        meta = [json.loads(m.decode("utf-8") if isinstance(m, (bytes, bytearray)) else str(m))
                                for m in meta_raw]
                        for k in range(x_ca.shape[0]):
                            st = state_to_id(meta[k].get("state", ""))
                            if x_mk[k].sum() > 0:
                                X_pool.append((k, x_ca[k], x_mk[k], st))

                    # ---- Sequence embeddings (optional, one per chain)
                    seq_emb = None
                    if self.use_seqemb and "seq_embed" in fh and "esm2_t33_650M_UR50D" in fh["seq_embed"]:
                        if "layer_33" in fh["seq_embed/esm2_t33_650M_UR50D"]:
                            seq_emb = fh["seq_embed/esm2_t33_650M_UR50D/layer_33"][:]  # [L, D]

                if not N_pool and not X_pool:
                    continue

                # Decide sampling mix per-entry
                if N_pool and X_pool:
                    p = float(p_cross)
                elif X_pool:
                    p = 1.0
                else:
                    p = 0.0

                L = (N_pool[0][1].shape[0] if N_pool else X_pool[0][1].shape[0])
                self.entries.append(dict(
                    h5=h5, N=N_pool, X=X_pool, L=L, seq=seq_emb, p_cross=p
                ))

        if len(self.entries) == 0:
            raise RuntimeError(f"No usable items found in manifest {manifest_csv}")

    def _load_dihedrals_k(self, h5_path: str, k: int, group: str,
                          coords_np: np.ndarray, mask_np: np.ndarray) -> torch.Tensor:
        """
        Load torsion sin/cos for a specific conformer index k, from a given group:
          group in {"root", "crosspdb"}.
        Falls back to pseudo-torsions if not available.
        Returns [L,6] float tensor.
        """
        cache_key = (h5_path, group)
        phi = psi = omega = None

        # Try cache
        if cache_key in self._dih_cache:
            phi, psi, omega = self._dih_cache[cache_key]

        # Load from file once if not cached
        if phi is None:
            try:
                with h5py.File(h5_path, "r") as fh:
                    prefix = "" if group == "root" else "crosspdb/"
                    have = all(name in fh for name in (
                        f"{prefix}torsion_phi_sincos",
                        f"{prefix}torsion_psi_sincos",
                        f"{prefix}torsion_omega_sincos",
                    ))
                    if have:
                        phi = fh[f"{prefix}torsion_phi_sincos"][:]     # [K, L, 2]
                        psi = fh[f"{prefix}torsion_psi_sincos"][:]     # [K, L, 2]
                        omega = fh[f"{prefix}torsion_omega_sincos"][:] # [K, L, 2]
                        self._dih_cache[cache_key] = (phi, psi, omega)
            except Exception:
                phi = psi = omega = None

        ph = phi[k]      # [L,2]
        ps = psi[k]      # [L,2]
        om = omega[k]    # [L,2]
        dihed = np.concatenate([ph, ps, om], axis=-1)  # [L,6]

        return torch.from_numpy(dihed.astype(np.float32))

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx):
        e = self.entries[idx]
        use_cross = (self.rng.random() < e["p_cross"]) and len(e["X"]) > 0

        # Unpack now includes conformer index 'k'
        pool = e["X"] if use_cross else e["N"]
        k, coords_np, mask_np, st = self.rng.choice(pool)

        coords = torch.from_numpy(coords_np).float()          # [L,3]
        mask   = torch.from_numpy(mask_np.astype(np.float32)) # [L]

        valid_coords = coords[mask.bool()]
        if len(valid_coords) > 0:
            centroid = valid_coords.mean(dim=0)
            coords = coords - centroid
            
        state  = torch.tensor(st, dtype=torch.long)
        seqemb = None
        if e["seq"] is not None:
            seqemb = torch.from_numpy(e["seq"]).float()       # [L,D]

        # Load matching dihedrals for this exact conformer
        group = "crosspdb" if use_cross else "root"
        dihedrals = self._load_dihedrals_k(e["h5"], k, group, coords_np, mask_np)

        return coords, mask, state, seqemb, dihedrals, e["L"], e["h5"]


def collate_pad(batch):
    """
    Returns:
      coords [B,Lmax,3], mask [B,Lmax], states [B], seqemb [B,Lmax,D]|None,
      dihedrals [B,Lmax,6], lengths [B], h5 list
    """
    B = len(batch)
    Lmax = max(b[0].shape[0] for b in batch)

    coords = torch.zeros(B, Lmax, 3, dtype=batch[0][0].dtype)
    mask   = torch.zeros(B, Lmax,     dtype=batch[0][1].dtype)
    states = torch.zeros(B,           dtype=torch.long)
    dihedrals = torch.zeros(B, Lmax, 6, dtype=batch[0][4].dtype)

    # Detect if ANY item has seqemb; if so, allocate using its D
    any_seq = any(b[3] is not None for b in batch)
    seqemb = None
    D = None
    if any_seq:
        for b in batch:
            if b[3] is not None:
                D = b[3].shape[-1]
                break
        seqemb = torch.zeros(B, Lmax, D, dtype=batch[0][3].dtype if batch[0][3] is not None else torch.float32)

    lengths = []
    h5s = []
    for i, (c, m, s, emb, dih, L, h5) in enumerate(batch):
        Li = c.shape[0]
        coords[i, :Li] = c
        mask[i, :Li]   = m
        states[i]      = s
        dihedrals[i, :Li] = dih
        if seqemb is not None and emb is not None:
            seqemb[i, :Li] = emb
        lengths.append(Li)
        h5s.append(h5)

    return coords, mask, states, seqemb, dihedrals, torch.tensor(lengths), h5s


def create_data_loaders(manifest_train: str, manifest_val: str, batch_size: int = 16,
                       p_cross: float = 0.5, use_seqemb: bool = False, seed: int = 13,
                       num_workers: int = 2):
    """
    Create training and validation data loaders.
    
    Args:
        manifest_train: path to training manifest CSV
        manifest_val: path to validation manifest CSV
        batch_size: batch size
        p_cross: probability of sampling from cross-PDB pool
        use_seqemb: whether to use sequence embeddings
        seed: random seed
        num_workers: number of data loader workers
        
    Returns:
        tuple: (train_loader, val_loader, seqemb_dim)
    """
    # Create datasets
    tr_ds = EnsembleDataset(manifest_train, p_cross=p_cross, use_seqemb=use_seqemb, seed=seed)
    va_ds = EnsembleDataset(manifest_val, p_cross=p_cross, use_seqemb=use_seqemb, seed=seed+1)
    
    # Create data loaders
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_pad, 
                       num_workers=num_workers, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_pad, 
                       num_workers=num_workers, pin_memory=True)

    # Check for sequence embeddings
    has_emb = 0
    n = 200
    for _ in range(min(n, len(tr_ds))):
        _,_,_,emb,_,_,_ = tr_ds[random.randrange(len(tr_ds))]
        if emb is not None:
            has_emb += 1
    print(f"[check] {has_emb}/{min(n,len(tr_ds))} train items have ESM embeddings")

    # Figure seqemb dim if used
    seqemb_dim = None
    if use_seqemb:
        # Peek until we find one non-None
        for _ in range(min(10, len(tr_ds))):
            _,_,_,emb,_,_,_ = tr_ds[random.randrange(len(tr_ds))]
            if emb is not None:
                seqemb_dim = emb.shape[-1]
                break
        if seqemb_dim is None:
            raise RuntimeError("use_seqemb was set but no ESM embeddings found in H5 under seq_embed/esm2_t33_650M_UR50D/layer_33")

    return tr_dl, va_dl, seqemb_dim
