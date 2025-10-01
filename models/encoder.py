#!/usr/bin/env python3
"""
Protein VAE Encoder Module
Contains the encoder components for the hierarchical CVAE model.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SinusoidalPE(nn.Module):
    """Sinusoidal positional encoding for transformer layers."""
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)  # [max_len, d_model]
    
    def forward(self, x):
        # x: [B,L,d_model]
        return x + self.pe[:x.size(1)]


class EncTransformer(nn.Module):
    """Basic transformer encoder with positional encoding."""
    def __init__(self, in_dim: int, d_model: int = 512, nhead: int = 16, 
                 ff: int = 1024, nlayers: int = 6, dropout: float = 0.1, 
                 proj_in: bool = True):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model) if proj_in and in_dim != d_model else nn.Identity()
        self.pe = SinusoidalPE(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff, 
            dropout=dropout, norm_first=True, batch_first=True
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.ln = nn.LayerNorm(d_model)
    
    def forward(self, x, mask):
        """
        x: [B,L,in_dim], mask: [B,L] 1=valid,0=pad
        """
        x = self.proj(x)
        x = self.pe(x)
        x = self.enc(x, src_key_padding_mask=~mask.bool())
        x = self.ln(x)
        return x  # [B,L,d_model]


class DihedralAwareEncoder(nn.Module):
    """
    Enhanced encoder that combines sequence embeddings, dihedral angles, and coordinates
    into a unified geometric representation for protein structures.
    """
    def __init__(self, seq_dim: Optional[int], dihedral_dim: int = 6, d_model: int = 512, 
                 nhead: int = 16, ff: int = 2048, nlayers: int = 6, dropout: float = 0.1):
        super().__init__()
        self.seq_dim = seq_dim
        self.dihedral_dim = dihedral_dim
        self.d_model = d_model
        
        # Multi-modal input projections
        if seq_dim is not None:
            self.seq_proj = nn.Linear(seq_dim, d_model // 2)
            self.use_sequence = True
        else:
            self.seq_proj = None
            self.use_sequence = False
            
        self.dihedral_proj = nn.Linear(dihedral_dim, d_model // 4)
        self.coord_proj = nn.Linear(3, d_model // 4)
        
        # If no sequence embeddings, adjust dimensions
        final_dim = d_model // 2 if not self.use_sequence else d_model
        
        # Geometric feature fusion
        self.feature_fusion = nn.Sequential(
            nn.Linear(final_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Transformer encoder with positional encoding
        self.pe = SinusoidalPE(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff, 
            dropout=dropout, norm_first=True, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.ln = nn.LayerNorm(d_model)
        
        # Geometric attention for local interactions
        self.geom_res_scale = nn.Parameter(torch.tensor(0.1))
        self.geometric_attention = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead//2, dropout=dropout, batch_first=True
        )
        
    def forward(self, sequence_emb: Optional[torch.Tensor], coords: torch.Tensor, 
                dihedrals: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            sequence_emb: [B, L, seq_dim] or None
            coords: [B, L, 3] Cα coordinates  
            dihedrals: [B, L, 6] sin/cos of phi/psi/omega angles
            mask: [B, L] valid residue mask
            
        Returns:
            [B, L, d_model] encoded features
        """
        B, L = coords.shape[:2]
        
        # Simple scaling without destroying coordinate meaning
        coord_feat = self.coord_proj(coords * 0.1)    # [B, L, d_model//4] - gentle scaling
        dihedral_feat = self.dihedral_proj(dihedrals)  # [B, L, d_model//4]
        
        # Handle sequence embeddings
        if self.use_sequence and sequence_emb is not None:
            seq_feat = self.seq_proj(sequence_emb)  # [B, L, d_model//2]
            combined = torch.cat([seq_feat, coord_feat, dihedral_feat], dim=-1)
        else:
            # No sequence embeddings - use geometric features only
            combined = torch.cat([coord_feat, dihedral_feat], dim=-1)  # [B, L, d_model//2]
            
        # Fuse features
        features = self.feature_fusion(combined)  # [B, L, d_model]
        
        # Add positional encoding
        features = self.pe(features)
        
        # Apply geometric attention for local structure awareness
        attn_mask = ~mask.bool() if mask is not None else None
        attn_out, _ = self.geometric_attention(
                features, features, features, 
                key_padding_mask=attn_mask
            )
        # Scale down attention output to prevent explosion
        features = features + self.geom_res_scale * attn_out
        
        # Transform with attention to global context
        padding_mask = ~mask.bool() if mask is not None else None
        encoded = self.transformer(features, src_key_padding_mask=padding_mask)
        encoded = self.ln(encoded)
        
        return encoded


class HierLatent(nn.Module):
    """Hierarchical latent space with global and local components."""
    def __init__(self, d_model: int, state_dim: int = 32, z_g: int = 64, z_l: int = 32):
        super().__init__()
        # heads consume per-residue enc + state replicated per residue
        self.global_head = nn.Sequential(nn.Linear(d_model + state_dim, 256), nn.ReLU(), nn.Linear(256, 2*z_g))
        self.local_head  = nn.Sequential(nn.Linear(d_model + state_dim, 256), nn.ReLU(), nn.Linear(256, 2*z_l))
        
        with torch.no_grad():
            # global_head last Linear outputs 2*z_g: [mu_g | lv_g]
            self.global_head[-1].bias[z_g:] = -2.0
            self.local_head[-1].bias[z_l:]  = -2.0

    def forward(self, H, mask, st_rep):
        """
        H: [B,L,d_model]; st_rep: [B,L,state_dim]; mask: [B,L]
        """
        B,L,_ = H.shape
        X = torch.cat([H, st_rep], dim=-1)  # [B,L,d_model+state_dim]
        # global: masked mean
        w = mask.unsqueeze(-1)              # [B,L,1]
        gmean = (X * w).sum(1) / w.sum(1).clamp_min(1e-6)   # [B,d_model+state_dim]
        g = self.global_head(gmean)                          # [B,2*z_g]
        mu_g, lv_g = torch.chunk(g, 2, dim=-1)

        # local: per residue
        l = self.local_head(X)                               # [B,L,2*z_l]
        mu_l, lv_l = torch.chunk(l, 2, dim=-1)
        return mu_g, lv_g, mu_l, lv_l


class ProteinEncoder(nn.Module):
    """
    Main encoder class that combines all encoding components.
    """
    def __init__(self, seqemb_dim: Optional[int], state_vocab: int = 3,
                 d_model: int = 512, nhead: int = 8, ff: int = 1024, nlayers: int = 6,
                 z_g: int = 64, z_l: int = 32, state_dim: int = 32, dropout: float = 0.1,
                 use_dihedrals: bool = True):
        super().__init__()
        self.seqemb_dim = seqemb_dim
        self.use_dihedrals = use_dihedrals
        
        # Choose encoder based on dihedral usage
        if self.use_dihedrals:
            self.enc = DihedralAwareEncoder(
                seqemb_dim, dihedral_dim=6, d_model=d_model, 
                nhead=nhead, ff=ff, nlayers=nlayers, dropout=dropout
            )
        else:
            # Fallback to basic transformer if no dihedrals
            input_dim = seqemb_dim if seqemb_dim is not None else 3
            self.enc = EncTransformer(input_dim, d_model, nhead, ff, nlayers, dropout)
            
        self.state_emb = nn.Embedding(state_vocab, state_dim)
        self.latent = HierLatent(d_model, state_dim, z_g, z_l)

    def reparam(self, mu, lv):
        """Reparameterization trick for VAE."""
        lv = lv.clamp(min=-10.0, max=10.0)     # std in ~[0.007, 148]
        std = torch.exp(0.5 * lv)
        eps = torch.randn_like(std)
        z = mu + eps * std
        z = torch.clamp(z, -20.0, 20.0)        # optional extra guard
        return z

    def forward(self, seqemb_or_none, coords, dihedrals, mask, state_ids):
        """
        Forward pass with dihedral-aware encoding.
        
        Args:
            seqemb_or_none: [B,L,seq_dim] or None - sequence embeddings
            coords: [B,L,3] - Cα coordinates
            dihedrals: [B,L,6] - backbone dihedral sin/cos values
            mask: [B,L] - valid residue mask
            state_ids: [B] - protein state IDs
            
        Returns:
            z_g: [B,zg] global latents
            z_l: [B,L,zl] local latents  
            mu_g, lv_g, mu_l, lv_l: latent parameters for KL loss
        """
        # Use dihedral-aware encoder
        if self.use_dihedrals:
            H = self.enc(seqemb_or_none, coords, dihedrals, mask)  # [B,L,d_model]
        else:
            # Use coordinates as input if no dihedrals
            H = self.enc(coords, mask)

        st = self.state_emb(state_ids)           # [B,state_dim]
        st_rep = st.unsqueeze(1).expand(-1, H.size(1), -1)  # [B,L,state_dim]

        mu_g, lv_g, mu_l, lv_l = self.latent(H, mask, st_rep)
        z_g = self.reparam(mu_g, lv_g)           # [B,zg]
        z_l = self.reparam(mu_l, lv_l)           # [B,L,zl]

        return z_g, z_l, mu_g, lv_g, mu_l, lv_l
