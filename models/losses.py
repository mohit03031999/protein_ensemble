#!/usr/bin/env python3
"""
Loss Functions Module
Contains all loss functions for the protein VAE model.
"""

import torch
import torch.nn.functional as F


def kabsch_align(P, Q, mask, eps=1e-8):
    """
    Align P->Q with masked Kabsch.
    P,Q: [B,L,3]; mask: [B,L] (1 valid)
    """
    B,L,_ = P.shape
    w = mask.unsqueeze(-1)  # [B,L,1]
    Pc = (P*w).sum(1) / w.sum(1).clamp_min(eps)  # [B,3]
    Qc = (Q*w).sum(1) / w.sum(1).clamp_min(eps)
    P0 = P - Pc[:,None,:]
    Q0 = Q - Qc[:,None,:]
    # covariance
    C = torch.einsum("bli,blj->bij", P0*w, Q0*w)  # [B,3,3]
    
    # Add regularization to prevent singular matrices
    C = C + eps * torch.eye(3, device=C.device).unsqueeze(0)
    
    U,S,Vt = torch.linalg.svd(C)
    d = torch.sign(torch.det(U @ Vt))
    # Handle case where determinant is zero
    d = torch.where(torch.abs(d) < eps, torch.ones_like(d), d)
    
    D = torch.diag_embed(torch.stack([torch.ones(B, device=P.device), torch.ones(B, device=P.device), d], dim=1))
    R = U @ D @ Vt
    Paln = P0 @ R.transpose(1,2) + Qc[:,None,:]
    return Paln


def recon_loss_kabsch(pred, target, mask):
    """Reconstruction loss using Kabsch alignment."""
    pred_aln = kabsch_align(pred, target, mask)
    diff = (pred_aln - target).pow(2).sum(-1)  # [B,L]
    return (diff * mask).sum() / mask.sum().clamp_min(1.0)


def pair_distance_loss(pred, target, mask, stride=4):
    """
    Subsample residues every 'stride' to stabilize long-range geometry.
    """
    idx = torch.arange(0, pred.size(1), stride, device=pred.device)
    P = pred[:, idx, :]     # [B,M,3]
    T = target[:, idx, :]
    m = mask[:, idx]
    # pair masks
    M = (m[:, :, None] * m[:, None, :]).float()  # [B,M,M]
    dP = torch.cdist(P, P)                       # [B,M,M]
    dT = torch.cdist(T, T)
    return ((dP - dT).abs() * M).sum() / M.sum().clamp_min(1.0)


def _kl_unit_gauss(mu, lv, reduce_dims=None):
    """KL divergence with unit Gaussian prior."""
    # clamp logvar; keep consistent with reparam bounds
    lv = lv.clamp(min=-10.0, max=10.0)
    # KL(q||p) for diag Gaussians with p=N(0,I): 
    # 0.5 * sum(exp(lv) + mu^2 - 1 - lv)
    kl = 0.5 * (lv.exp() + mu.pow(2) - 1.0 - lv)
    if reduce_dims is None:
        return kl
    return kl.sum(dim=reduce_dims)


def kl_global(mu, lv):
    """Global KL divergence loss."""
    return _kl_unit_gauss(mu, lv, reduce_dims=1).mean()


def kl_local(mu, lv, mask):
    """Local KL divergence loss."""
    kl = _kl_unit_gauss(mu, lv, reduce_dims=-1)      # [B,L]
    return (kl * mask).sum() / mask.sum().clamp_min(1.0)


def dihedral_consistency_loss(pred_dihedrals, target_dihedrals, mask):
    """Dihedral consistency loss between predicted and target dihedrals."""   
    if pred_dihedrals is None or target_dihedrals is None: 
        return torch.tensor(0.0, device=mask.device)
    valid = (mask.unsqueeze(-1).bool() &
             torch.isfinite(pred_dihedrals) &
             torch.isfinite(target_dihedrals))
    diff  = torch.where(valid, pred_dihedrals - target_dihedrals, torch.zeros_like(pred_dihedrals))
    den   = valid.float().sum().clamp_min(1.0)
    return (diff.pow(2).sum() / den)


def ramachandran_loss(dihedrals, mask, aa_types=None):
    """
    Physics-informed loss based on Ramachandran plot preferences.
    Penalizes dihedral combinations that are energetically unfavorable.
    """
    if dihedrals.numel() == 0:
        return torch.tensor(0.0, device=mask.device)
        
    # Extract phi and psi angles from sin/cos
    sin_phi, cos_phi = dihedrals[..., 0], dihedrals[..., 1]  # [B,L]
    sin_psi, cos_psi = dihedrals[..., 2], dihedrals[..., 3]  # [B,L]
    
    # Convert to angles (radians)
    phi = torch.atan2(sin_phi, cos_phi)  # [B,L]
    psi = torch.atan2(sin_psi, cos_psi)  # [B,L]
    
    # Simple Ramachandran potential (can be made more sophisticated)
    # Favor alpha-helical region (phi ~ -60°, psi ~ -45°)
    alpha_phi = torch.tensor(-1.047, device=phi.device)  # -60 degrees
    alpha_psi = torch.tensor(-0.785, device=psi.device)  # -45 degrees
    
    # Favor beta-sheet region (phi ~ -120°, psi ~ 120°)
    beta_phi = torch.tensor(-2.094, device=phi.device)   # -120 degrees  
    beta_psi = torch.tensor(2.094, device=psi.device)    # 120 degrees
    
    # Compute distance to favorable regions
    alpha_dist = ((phi - alpha_phi)**2 + (psi - alpha_psi)**2)
    beta_dist = ((phi - beta_phi)**2 + (psi - beta_psi)**2)
    
    # Use minimum distance to any favorable region
    min_dist = torch.min(alpha_dist, beta_dist)
    
    # Apply mask and return mean
    rama_penalty = (min_dist * mask).sum() / mask.sum().clamp_min(1.0)
    
    return rama_penalty * 0.1  # Scale factor


def omega_trans_loss(dihedrals, mask):
    """
    Encourage trans peptide bonds (omega ~ 180°).
    """
    if dihedrals.numel() == 0:
        return torch.tensor(0.0, device=mask.device)
        
    sin_omega = torch.nan_to_num(dihedrals[..., 4])
    cos_omega = torch.nan_to_num(dihedrals[..., 5])
    m = mask.float()
    trans_penalty = ((cos_omega + 1.0)**2 + sin_omega**2) * m
    den = m.sum().clamp_min(1.0)
    return trans_penalty.sum() / den * 0.05


def _dihedral_from_four(p0, p1, p2, p3, eps=1e-8):
    """
    Compute dihedral angles from four points.
    p*: [B, M, 3] -> returns (sin, cos) each [B, M]
    """
    b0 = p1 - p0
    b1 = p2 - p1
    b2 = p3 - p2

    b1n = F.normalize(b1, dim=-1, eps=eps)
    n0  = F.normalize(torch.cross(b0, b1, dim=-1), dim=-1, eps=eps)
    n1  = F.normalize(torch.cross(b1, b2, dim=-1), dim=-1, eps=eps)

    x = (n0 * n1).sum(dim=-1)              # [B, M]
    y = (torch.cross(n0, n1, dim=-1) * b1n).sum(dim=-1)  # [B, M]
    
    # Add numerical stability to prevent NaN in atan2
    x = torch.clamp(x, -1.0 + eps, 1.0 - eps)
    y = torch.clamp(y, -1.0 + eps, 1.0 - eps)
    
    # Check for edge cases that could cause NaN
    magnitude = torch.sqrt(x**2 + y**2)
    valid_mask = magnitude > eps
    
    # Compute angles only for valid cases
    ang = torch.zeros_like(x)
    ang[valid_mask] = torch.atan2(y[valid_mask], x[valid_mask])
    
    return torch.sin(ang), torch.cos(ang)


def compute_dihedrals_from_coords(coords, mask):
    """Compute dihedral angles from coordinates."""
    B, L, _ = coords.shape
    device, dtype = coords.device, coords.dtype
    out = torch.zeros(B, L, 6, device=device, dtype=dtype)
    if L < 4: return out

    m = mask.bool()

    # shared windows
    p0, p1, p2, p3 = coords[:, :-3], coords[:, 1:-2], coords[:, 2:-1], coords[:, 3:]
    quad_m = (m[:, :-3] & m[:, 1:-2] & m[:, 2:-1] & m[:, 3:])  # [B, L-3]

    s_all, c_all = _dihedral_from_four(p0, p1, p2, p3)
    s_all = torch.nan_to_num(s_all, nan=0.0)
    c_all = torch.nan_to_num(c_all, nan=0.0)

    # φ at i = 2..L-2
    out[:, 2:-1, 0] = torch.where(quad_m, s_all, torch.zeros_like(s_all))
    out[:, 2:-1, 1] = torch.where(quad_m, c_all, torch.zeros_like(c_all))

    # ψ at i = 1..L-2 (same s_all/c_all, different placement)
    out[:, 1:-2, 2] = torch.where(quad_m, s_all, torch.zeros_like(s_all))
    out[:, 1:-2, 3] = torch.where(quad_m, c_all, torch.zeros_like(c_all))

    # ω with skip pattern
    if L >= 5:
        q0, q1, q2, q3 = coords[:, :-4], coords[:, 1:-3], coords[:, 3:-1], coords[:, 4:]
        quad_m2 = (m[:, :-4] & m[:, 1:-3] & m[:, 3:-1] & m[:, 4:])
        s_om, c_om = _dihedral_from_four(q0, q1, q2, q3)
        s_om = torch.nan_to_num(s_om, nan=0.0)
        c_om = torch.nan_to_num(c_om, nan=0.0)
        out[:, 2:-2, 4] = torch.where(quad_m2, s_om, torch.zeros_like(s_om))
        out[:, 2:-2, 5] = torch.where(quad_m2, c_om, torch.zeros_like(c_om))

    return out


def compute_total_loss(pred_coords, target_coords, mask, mu_g, lv_g, mu_l, lv_l,
                      target_dihedrals, klw_g, klw_l, w_pair, pair_stride,
                      w_dihedral=0.1, w_rama=0.01):
    """
    Compute total loss combining all components.
    
    Args:
        pred_coords: [B,L,3] predicted coordinates
        target_coords: [B,L,3] target coordinates
        mask: [B,L] valid residue mask
        mu_g, lv_g, mu_l, lv_l: latent parameters
        target_dihedrals: [B,L,6] target dihedral angles
        klw_g, klw_l: KL loss weights
        w_pair: pair distance loss weight
        pair_stride: stride for pair distance loss
        w_dihedral: dihedral loss weight
        w_rama: ramachandran loss weight
        
    Returns:
        dict with individual loss components and total loss
    """
    # Basic reconstruction losses
    loss_rec = recon_loss_kabsch(pred_coords, target_coords, mask)
    loss_pair = pair_distance_loss(pred_coords, target_coords, mask, stride=pair_stride)
    
    # KL losses
    loss_kg = kl_global(mu_g, lv_g)
    loss_kl = kl_local(mu_l, lv_l, mask)

    # Predicted dihedrals from predicted coords
    pred_dih = compute_dihedrals_from_coords(pred_coords, mask)  # [B,L,6]

    # Consistency w.r.t. target dihedrals
    loss_dih_cons = dihedral_consistency_loss(pred_dih, target_dihedrals, mask)

    # Physics priors on predicted torsions
    loss_rama_pred = ramachandran_loss(pred_dih, mask)
    loss_omega_pred = omega_trans_loss(pred_dih, mask)
    loss_dihedral = loss_dih_cons + loss_omega_pred

    # Weighted total
    loss = loss_rec \
         + w_pair * loss_pair \
         + klw_g  * loss_kg \
         + klw_l  * loss_kl \
         + w_dihedral * loss_dihedral \
         + w_rama     * loss_rama_pred

    return {
        'total': loss,
        'reconstruction': loss_rec,
        'pair_distance': loss_pair,
        'kl_global': loss_kg,
        'kl_local': loss_kl,
        'dihedral_consistency': loss_dih_cons,
        'omega_trans': loss_omega_pred,
        'ramachandran': loss_rama_pred,
        'dihedral_total': loss_dihedral
    }
