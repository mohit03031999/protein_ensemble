#!/usr/bin/env python3
"""
Protein VAE Model Module
Main model class that combines encoder and decoder components.
"""

import torch
import torch.nn as nn
from typing import Optional

from encoder import ProteinEncoder
from en_gnn_decoder import ResidueDecoder


class HierCVAE(nn.Module):
    """
    Hierarchical Conditional VAE for protein structure generation.
    Combines encoder and decoder components.
    """
    def __init__(self, seqemb_dim: Optional[int], state_vocab: int = 3,
                 d_model: int = 512, nhead: int = 8, ff: int = 1024, nlayers: int = 6,
                 z_g: int = 64, z_l: int = 32, state_dim: int = 32, dropout: float = 0.1,
                 equivariant: bool = True, decoder_hidden: int = 256, use_dihedrals: bool = True):
        super().__init__()
        self.seqemb_dim = seqemb_dim
        self.equivariant = equivariant
        self.use_dihedrals = use_dihedrals
        
        # Initialize encoder and decoder
        self.encoder = ProteinEncoder(
            seqemb_dim=seqemb_dim, state_vocab=state_vocab,
            d_model=d_model, nhead=nhead, ff=ff, nlayers=nlayers,
            z_g=z_g, z_l=z_l, state_dim=state_dim, dropout=dropout,
            use_dihedrals=use_dihedrals
        )
        
        self.decoder = ResidueDecoder(
            z_g=z_g, z_l=z_l, state_dim=state_dim,
            hidden=decoder_hidden, dropout=dropout, equivariant=equivariant
        )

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
            pred_coords: [B,L,3] predicted coordinates
            mu_g, lv_g, mu_l, lv_l: latent parameters for KL loss
        """
        # Encode to latents
        z_g, z_l, mu_g, lv_g, mu_l, lv_l = self.encoder(
            seqemb_or_none, coords, dihedrals, mask, state_ids
        )
        
        # Get state embeddings for decoder
        st = self.encoder.state_emb(state_ids)  # [B,state_dim]
        st_rep = st.unsqueeze(1).expand(-1, coords.size(1), -1)  # [B,L,state_dim]

        # Decode to coordinates
        pred_coords = self.decoder(z_g, z_l, st_rep, mask=mask)  # [B,L,3]

        return pred_coords, mu_g, lv_g, mu_l, lv_l

    def encode(self, seqemb_or_none, coords, dihedrals, mask, state_ids):
        """Encode inputs to latent space."""
        return self.encoder(seqemb_or_none, coords, dihedrals, mask, state_ids)
    
    def decode(self, z_g, z_l, state_ids, mask=None):
        """Decode latents to coordinates."""
        st = self.encoder.state_emb(state_ids)
        st_rep = st.unsqueeze(1).expand(-1, z_l.size(1), -1)
        return self.decoder(z_g, z_l, st_rep, mask=mask)
    
    def sample(self, state_ids, mask, seqemb_or_none=None, num_samples=1):
        """
        Sample new conformations from the model.
        
        Args:
            state_ids: [B] protein state IDs
            mask: [B,L] valid residue mask
            seqemb_or_none: [B,L,seq_dim] or None - sequence embeddings
            num_samples: number of samples to generate
            
        Returns:
            coords: [B*num_samples,L,3] sampled coordinates
        """
        B = state_ids.size(0)
        device = state_ids.device
        
        # Sample from prior
        z_g = torch.randn(B * num_samples, self.encoder.latent.global_head[-1].out_features // 2, device=device)
        z_l = torch.randn(B * num_samples, mask.size(1), self.encoder.latent.local_head[-1].out_features // 2, device=device)
        
        # Expand state_ids and mask
        state_ids_expanded = state_ids.repeat_interleave(num_samples)
        mask_expanded = mask.repeat_interleave(num_samples, dim=0)
        
        # Decode
        coords = self.decode(z_g, z_l, state_ids_expanded, mask=mask_expanded)
        
        return coords
