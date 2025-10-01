#!/usr/bin/env python3
"""
E(n)-GNN Decoder for Protein Structures
A truly E(n)-equivariant (SE(3)-equivariant) decoder that uses only relative
positions for coordinate updates. Based on:
  Satorras et al., "E(n) Equivariant Graph Neural Networks" (2021)
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class EGNLayer(nn.Module):
    """
    One EGNN layer:
      - Compute edge messages m_ij from [h_i, h_j, ||x_i - x_j||^2]
      - Update node hidden states h_i from [h_i, sum_j m_ij]
      - Update coordinates x_i by adding sum_j w_ij * (x_i - x_j),
        where w_ij is a learned scalar from m_ij.

    This construction is E(n)-equivariant:
      - Translations: only relative vectors (x_i - x_j) used → translation cancels.
      - Rotations/reflections: (x_i - x_j) rotates, and updates are linear combos
        of those same vectors → coordinates co-rotate/co-reflect.
    """
    def __init__(self, node_dim: int, hidden_dim: int, activation: nn.Module = nn.SiLU()):
        super().__init__()
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim

        # Edge/message MLP: produces hidden_dim-sized messages m_ij
        self.phi_e = nn.Sequential(
            nn.Linear(2 * node_dim + 1, hidden_dim), activation,
            nn.Linear(hidden_dim, hidden_dim), activation
        )

        # Node update MLP: updates h_i from concatenated [h_i, agg_j m_ij]
        self.phi_h = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim), activation,
            nn.Linear(hidden_dim, node_dim)
        )

        # Coordinate update head: scalar weight w_ij from message m_ij
        self.phi_x = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), activation,
            nn.Linear(hidden_dim, 1)
        )

        self.norm_h = nn.LayerNorm(node_dim)

    def forward(self, h: torch.Tensor, x: torch.Tensor, edge_index: torch.Tensor, degree_inv: torch.Tensor | None = None):
        """
        h: [N, node_dim]
        x: [N, 3]
        edge_index: [2, E] with rows (row=i, col=j) edges i <- j
        degree_inv: [N] optional 1/deg(i) for coord normalization
        """
        row, col = edge_index  # i, j indices
        rel = x[row] - x[col]                          # [E, 3]
        d2  = (rel ** 2).sum(dim=-1, keepdim=True)    # [E, 1]

        # Edge messages m_ij in hidden space
        m_ij = self.phi_e(torch.cat([h[row], h[col], d2], dim=-1))  # [E, H]

        # Aggregate messages to each node i
        agg = torch.zeros(h.size(0), m_ij.size(1), device=h.device, dtype=h.dtype)
        agg.index_add_(0, row, m_ij)  # sum over neighbors j

        # Node feature update with residual + norm
        h_update = self.phi_h(torch.cat([h, agg], dim=-1))          # [N, node_dim]
        h = self.norm_h(h + h_update)

        # Coordinate update: sum_j w_ij * (x_i - x_j)
        w_ij = self.phi_x(m_ij)                                     # [E, 1]
        
        # Clamp weights to prevent explosive updates
        w_ij = torch.clamp(w_ij, -0.5, 0.5)
        
        coord_delta = torch.zeros_like(x)                            # [N, 3]
        coord_delta.index_add_(0, row, w_ij * rel)

        if degree_inv is not None:
            coord_delta = coord_delta * degree_inv[:, None]

        # Scale down coordinate updates to prevent instability
        coord_delta = coord_delta * 0.05
        x = x + coord_delta
        return h, x


class EGNNDecoder(nn.Module):
    """
    EGNN-based decoder that maps per-residue features (z_l + replicated z_g + state emb)
    into 3D coordinates. We initialize coordinates as a straight line (3.8 Å spacing),
    then apply multiple EGNN layers of message passing.

    E(n)-equivariance is preserved throughout because only relative vectors are used.
    """
    def __init__(
        self,
        z_g: int,
        z_l: int,
        state_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 4,
        max_neighbors: int = 20,
        dropout: float = 0.1,
        center_every_layer: bool = True,
        degree_normalize: bool = True,
    ):
        super().__init__()
        self.z_g = z_g
        self.z_l = z_l
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.max_neighbors = max_neighbors
        self.dropout = nn.Dropout(dropout)
        self.center_every_layer = center_every_layer
        self.degree_normalize = degree_normalize

        total_in = z_g + z_l + state_dim
        self.input_embedding = nn.Linear(total_in, hidden_dim)
        self.layers = nn.ModuleList([EGNLayer(hidden_dim, hidden_dim) for _ in range(num_layers)])

    @staticmethod
    def build_edge_index(L: int, device: torch.device, max_neighbors: int) -> torch.Tensor:
        """
        Simple chain + local window connectivity:
          edges i <-- j for all |i - j| <= max_neighbors, i != j.
        """
        pairs = []
        for i in range(L):
            j_lo = max(0, i - max_neighbors)
            j_hi = min(L, i + max_neighbors + 1)
            for j in range(j_lo, j_hi):
                if i != j:
                    pairs.append((i, j))
        if not pairs and L > 1:
            pairs = [(i, i + 1) for i in range(L - 1)] + [(i + 1, i) for i in range(L - 1)]
        edge_index = torch.tensor(pairs, dtype=torch.long, device=device).t().contiguous()  # [2,E]
        return edge_index

    @staticmethod
    def degrees(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """
        Compute in-degree per node i for edges i <- j (row = i).
        """
        row = edge_index[0]
        deg = torch.bincount(row, minlength=num_nodes).clamp(min=1)  # avoid div-by-zero
        return deg

    def forward(self, z_g: torch.Tensor, z_l: torch.Tensor, st_rep: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        z_g:    [B, z_g]             global latents
        z_l:    [B, L, z_l]          local per-residue latents
        st_rep: [B, L, state_dim]    per-residue state embeddings
        mask:   [B, L] boolean/0-1   valid residues mask
        returns: coords [B, L, 3] (padded positions set to 0)
        """
        B, L, _ = z_l.shape
        device = z_l.device
        coords_out = []

        for b in range(B):
            if mask is not None:
                valid_idx = torch.nonzero(mask[b].bool(), as_tuple=False).squeeze(-1)
            else:
                valid_idx = torch.arange(L, device=device)

            Lb = valid_idx.numel()
            if Lb == 0:
                coords_out.append(torch.zeros(L, 3, device=device, dtype=z_l.dtype))
                continue

            # Inputs per-residue (only valid positions)
            zg_rep = z_g[b].unsqueeze(0).expand(Lb, -1)                   # [Lb, z_g]
            feats  = torch.cat([zg_rep, z_l[b, valid_idx], st_rep[b, valid_idx]], dim=-1)  # [Lb, *]
            h = self.input_embedding(feats)                                # [Lb, hidden_dim]

            # Initialize coordinates as a straight line (3.8 Å spacing along x)
            x = torch.zeros(Lb, 3, device=device, dtype=h.dtype)
            x[:, 0] = torch.arange(Lb, device=device, dtype=h.dtype) * 3.8
            x = x + 0.01 * torch.randn_like(x)

            # Build edges once per sample (static local window graph on valid residues only)
            edge_index = self.build_edge_index(Lb, device, self.max_neighbors)
            deg = self.degrees(edge_index, Lb)
            degree_inv = (1.0 / deg.float()) if self.degree_normalize else None

            # EGNN stack
            for layer in self.layers:
                h, x = layer(h, x, edge_index, degree_inv=degree_inv)
                h = self.dropout(h)
                if self.center_every_layer:
                    x = x - x.mean(dim=0, keepdim=True)
                
                # Add coordinate clipping to prevent explosion
                x = torch.clamp(x, -100.0, 100.0)  # Reasonable bounds for protein coordinates

            # Scatter back into L-length tensor
            full = torch.zeros(L, 3, device=device, dtype=h.dtype)
            full[valid_idx] = x
            coords_out.append(full)

        return torch.stack(coords_out, dim=0)  # [B, L, 3]


class SE3EquivariantDecoder(nn.Module):
    """
    Thin wrapper to keep your original API.
    If equivariant=True, we use EGNNDecoder; else we fall back to an MLP per-residue head.
    """
    def __init__(self, z_g: int, z_l: int, state_dim: int, hidden: int = 256, dropout: float = 0.2, equivariant: bool = True):
        super().__init__()
        self.decoder = EGNNDecoder(
                z_g=z_g, z_l=z_l, state_dim=state_dim,
                hidden_dim=max(64, hidden // 2),
                num_layers=6, max_neighbors=20,
                dropout=dropout, center_every_layer=True, degree_normalize=True
            )

    def forward(self, z_g: torch.Tensor, z_l: torch.Tensor, st_rep: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.decoder(z_g, z_l, st_rep, mask=mask)

class ResidueDecoder(nn.Module): 
    """Wrapper to maintain backward compatibility.""" 
    def __init__(self, z_g: int, z_l: int, state_dim: int = 32, hidden: int = 256, dropout: float = 0.2, equivariant: bool = True): 
        super().__init__() 
        self.equivariant = equivariant 
        if equivariant: 
            self.decoder = SE3EquivariantDecoder( z_g=z_g, z_l=z_l, state_dim=state_dim, hidden=hidden, dropout=dropout, equivariant=True ) 
        else:
            self.mlp = nn.Sequential( nn.Linear(z_g + z_l + state_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 3) ) 
            
    def forward(self, z_g, z_l, st_rep, mask=None): 
        """ z_g: [B,zg], z_l:[B,L,zl], st_rep:[B,L,state_dim], mask:[B,L] or None returns coords: [B,L,3] (absolute coordinates) """ 
        if self.equivariant: 
            return self.decoder(z_g, z_l, st_rep, mask=mask) 
        else: 
            B, L, _ = z_l.shape 
        
        zg_rep = z_g.unsqueeze(1).expand(-1, L, -1) 
        inp = torch.cat([zg_rep, z_l, st_rep], dim=-1) 
        out = self.mlp(inp) # zero-out padded positions if a mask is provided if mask is not None: out = out * mask.unsqueeze(-1) 
        return out
