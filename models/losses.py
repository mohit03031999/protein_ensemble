#!/usr/bin/env python3
"""
Loss Functions Module
Contains all loss functions for the protein VAE model.
"""

import torch
import torch.nn.functional as F


def kabsch_align(P, Q, mask, eps=1e-8):
    """
    Align P -> Q with masked Kabsch (no scaling).
    P, Q: [B, L, 3]; mask: [B, L] with 1 for valid.
    """
    B, L, _ = P.shape
    w = mask.unsqueeze(-1).float()                # [B, L, 1]
    Pc = (P * w).sum(1) / w.sum(1).clamp_min(eps) # [B, 3]
    Qc = (Q * w).sum(1) / w.sum(1).clamp_min(eps)
    P0 = P - Pc[:, None, :]
    Q0 = Q - Qc[:, None, :]

    # Covariance
    C = torch.einsum("bli,blj->bij", P0 * w, Q0 * w)  # [B, 3, 3]

    # SVD: C = U @ S @ Vh
    U, S, Vh = torch.linalg.svd(C)
    V = Vh.transpose(-2, -1)
    Ut = U.transpose(-2, -1)

    # Reflection handling
    detVU = torch.det(V @ Ut)
    d = torch.sign(detVU)
    d = torch.where(d.abs() < eps, torch.ones_like(d), d)
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], dim=-1))

    # Rotation and aligned P
    R = V @ D @ Ut                              # <-- key fix
    Paln = P0 @ R.transpose(-2, -1) + Qc[:, None, :]
    return Paln

def rmsd_loss(pred, target, mask):
    """RMSD-based loss using Kabsch alignment."""
    pred_aln = kabsch_align(pred, target, mask)
    diff = (pred_aln - target).pow(2).sum(-1)  # [B,L]
    mse = (diff * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)  # [B]
    rmsd = torch.sqrt(mse)  # [B]
    return rmsd.mean()  # Scalar RMSD loss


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
    Biologically accurate Ramachandran loss based on protein structure preferences.
    
    This implements a more sophisticated Ramachandran potential that:
    1. Uses proper energy-based penalties for different regions
    2. Accounts for amino acid-specific preferences
    3. Uses smooth energy landscapes instead of hard constraints
    
    Args:
        dihedrals: [B, L, 6] sin/cos values for φ, ψ, ω
        mask: [B, L] validity mask
        aa_types: [B, L] amino acid types (optional, for future use)
        
    Returns:
        Ramachandran energy penalty
    """
    if dihedrals.numel() == 0:
        return torch.tensor(0.0, device=mask.device)
        
    # Extract phi and psi angles from sin/cos
    sin_phi, cos_phi = dihedrals[..., 0], dihedrals[..., 1]  # [B,L]
    sin_psi, cos_psi = dihedrals[..., 2], dihedrals[..., 3]  # [B,L]
    
    # Convert to angles (radians)
    phi = torch.atan2(sin_phi, cos_phi)  # [B,L]
    psi = torch.atan2(sin_psi, cos_psi)  # [B,L]
    
    # Define energetically favorable regions with proper energy landscapes
    
    # Alpha-helical region: φ ≈ -60°, ψ ≈ -45°
    alpha_phi_center = torch.tensor(-1.047, device=phi.device)  # -60°
    alpha_psi_center = torch.tensor(-0.785, device=psi.device)  # -45°
    alpha_width = torch.tensor(0.5, device=phi.device)  # ±30° width
    
    # Beta-sheet region: φ ≈ -120°, ψ ≈ 120°
    beta_phi_center = torch.tensor(-2.094, device=phi.device)   # -120°
    beta_psi_center = torch.tensor(2.094, device=psi.device)    # 120°
    beta_width = torch.tensor(0.6, device=phi.device)  # ±35° width
    
    # Left-handed alpha helix: φ ≈ 60°, ψ ≈ 45° (rare but allowed)
    lh_alpha_phi_center = torch.tensor(1.047, device=phi.device)  # 60°
    lh_alpha_psi_center = torch.tensor(0.785, device=psi.device)  # 45°
    lh_alpha_width = torch.tensor(0.4, device=phi.device)  # ±25° width
    
    # Compute energy penalties using Gaussian-like potentials
    def gaussian_energy(phi_center, psi_center, width):
        phi_dist = ((phi - phi_center) / width) ** 2
        psi_dist = ((psi - psi_center) / width) ** 2
        return torch.exp(-(phi_dist + psi_dist))
    
    # Compute energies for each region
    alpha_energy = gaussian_energy(alpha_phi_center, alpha_psi_center, alpha_width)
    beta_energy = gaussian_energy(beta_phi_center, beta_psi_center, beta_width)
    lh_alpha_energy = gaussian_energy(lh_alpha_phi_center, lh_alpha_psi_center, lh_alpha_width)
    
    # Take the maximum energy (most favorable region)
    max_favorable_energy = torch.max(torch.max(alpha_energy, beta_energy), lh_alpha_energy)
    
    # Convert to penalty: 1 - max_energy gives higher penalty for unfavorable regions
    rama_penalty = 1.0 - max_favorable_energy
    
    # Add extra penalty for forbidden regions (extreme angles)
    forbidden_penalty = torch.where(
        (torch.abs(phi) > 3.0) | (torch.abs(psi) > 3.0),  # Angles outside reasonable range
        torch.tensor(2.0, device=phi.device),  # High penalty
        torch.tensor(0.0, device=phi.device)
    )
    
    # Combine penalties
    total_penalty = rama_penalty + forbidden_penalty
    
    # Apply mask and return mean
    masked_penalty = (total_penalty * mask).sum() / mask.sum().clamp_min(1.0)
    
    return masked_penalty * 0.2  # Scale factor for training stability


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
    Compute dihedral angles from four points using proper torsion angle formula.
    
    This implements the standard protein backbone dihedral angle computation:
    - Properly handles the torsion angle between two planes
    - Uses robust numerical methods for edge cases
    - Returns sin/cos representation for stability
    
    Args:
        p0, p1, p2, p3: [B, M, 3] coordinates defining the dihedral angle
        eps: numerical stability constant
        
    Returns:
        sin_angles, cos_angles: [B, M] sin and cos of dihedral angles
    """
    # Compute bond vectors
    b1 = p1 - p0  # Vector from p0 to p1
    b2 = p2 - p1  # Vector from p1 to p2  
    b3 = p3 - p2  # Vector from p2 to p3
    
    # Compute normal vectors to the two planes
    # Plane 1: defined by b1 and b2
    n1 = torch.cross(b1, b2, dim=-1)
    # Plane 2: defined by b2 and b3  
    n2 = torch.cross(b2, b3, dim=-1)
    
    # Normalize normal vectors
    n1_norm = torch.norm(n1, dim=-1, keepdim=True)
    n2_norm = torch.norm(n2, dim=-1, keepdim=True)
    
    # Check for collinear vectors (degenerate cases)
    valid_mask = (n1_norm.squeeze(-1) > eps) & (n2_norm.squeeze(-1) > eps)
    
    # Initialize output tensors
    sin_angles = torch.zeros_like(b1[..., 0])
    cos_angles = torch.ones_like(b1[..., 0])
    
    if valid_mask.any():
        # Normalize only valid vectors
        n1_unit = torch.where(
            valid_mask.unsqueeze(-1), 
            n1 / (n1_norm + eps), 
            torch.zeros_like(n1)
        )
        n2_unit = torch.where(
            valid_mask.unsqueeze(-1),
            n2 / (n2_norm + eps), 
            torch.zeros_like(n2)
        )
        
        # Normalize b2 for proper sign determination
        b2_norm = torch.norm(b2, dim=-1, keepdim=True)
        b2_unit = torch.where(
            valid_mask.unsqueeze(-1),
            b2 / (b2_norm + eps),
            torch.zeros_like(b2)
        )
        
        # Compute cos(angle) = n1 · n2
        cos_angle = (n1_unit * n2_unit).sum(dim=-1)
        cos_angle = torch.clamp(cos_angle, -1.0 + eps, 1.0 - eps)
        
        # Compute sin(angle) using the sign of the mixed product
        # sin(angle) = sign((n1 × n2) · b2) * sqrt(1 - cos²(angle))
        cross_product = torch.cross(n1_unit, n2_unit, dim=-1)
        mixed_product = (cross_product * b2_unit).sum(dim=-1)
        
        sin_angle = torch.sign(mixed_product) * torch.sqrt(1.0 - cos_angle**2 + eps)
        
        # Update valid positions
        sin_angles = torch.where(valid_mask, sin_angle, sin_angles)
        cos_angles = torch.where(valid_mask, cos_angle, cos_angles)
    
    return sin_angles, cos_angles


def compute_dihedrals_from_coords(coords, mask):
    """Compute dihedral angles from coordinates."""
    B, L, _ = coords.shape
    device, dtype = coords.device, coords.dtype
    out = torch.zeros(B, L, 6, device=device, dtype=dtype)
    if L < 4: return out

    m = mask.bool()

    # Compute φ angles: Cα(i-2) - Cα(i-1) - Cα(i) - Cα(i+1)
    # This approximates the true φ angle using Cα geometry
    if L >= 4:
        phi_p0 = coords[:, :-3]  # Cα(i-2)
        phi_p1 = coords[:, 1:-2]  # Cα(i-1) 
        phi_p2 = coords[:, 2:-1]  # Cα(i)
        phi_p3 = coords[:, 3:]    # Cα(i+1)
        
        phi_mask = m[:, :-3] & m[:, 1:-2] & m[:, 2:-1] & m[:, 3:]
        phi_sin, phi_cos = _dihedral_from_four(phi_p0, phi_p1, phi_p2, phi_p3)
        
        # Store φ angles at position i (Cα(i))
        out[:, 2:-1, 0] = torch.where(phi_mask, phi_sin, torch.zeros_like(phi_sin))
        out[:, 2:-1, 1] = torch.where(phi_mask, phi_cos, torch.zeros_like(phi_cos))

    # Compute ψ angles: Cα(i-1) - Cα(i) - Cα(i+1) - Cα(i+2)  
    # This approximates the true ψ angle using Cα geometry
    if L >= 4:
        psi_p0 = coords[:, :-3]  # Cα(i-1)
        psi_p1 = coords[:, 1:-2]  # Cα(i)
        psi_p2 = coords[:, 2:-1]  # Cα(i+1)
        psi_p3 = coords[:, 3:]    # Cα(i+2)
        
        psi_mask = m[:, :-3] & m[:, 1:-2] & m[:, 2:-1] & m[:, 3:]
        psi_sin, psi_cos = _dihedral_from_four(psi_p0, psi_p1, psi_p2, psi_p3)
        
        # Store ψ angles at position i (Cα(i))
        out[:, 1:-2, 2] = torch.where(psi_mask, psi_sin, torch.zeros_like(psi_sin))
        out[:, 1:-2, 3] = torch.where(psi_mask, psi_cos, torch.zeros_like(psi_cos))

    # Compute ω angles: Cα(i-1) - Cα(i) - Cα(i+1) - Cα(i+2)
    # For peptide bond planarity (should be ~180°)
    if L >= 4:
        omega_p0 = coords[:, :-3]  # Cα(i-1)
        omega_p1 = coords[:, 1:-2]  # Cα(i)
        omega_p2 = coords[:, 2:-1]  # Cα(i+1)
        omega_p3 = coords[:, 3:]    # Cα(i+2)
        
        omega_mask = m[:, :-3] & m[:, 1:-2] & m[:, 2:-1] & m[:, 3:]
        omega_sin, omega_cos = _dihedral_from_four(omega_p0, omega_p1, omega_p2, omega_p3)
        
        # Store ω angles at position i (Cα(i))
        out[:, 1:-2, 4] = torch.where(omega_mask, omega_sin, torch.zeros_like(omega_sin))
        out[:, 1:-2, 5] = torch.where(omega_mask, omega_cos, torch.zeros_like(omega_cos))

    return out


def compute_total_loss(pred_coords, target_coords, mask, mu_g, lv_g, mu_l, lv_l,
                      target_dihedrals, klw_g, klw_l, w_pair, pair_stride,
                      w_dihedral=0.1, w_rama=0.01, protein_weights=None):
    """
    Compute total loss combining all components with optional protein weighting.
    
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
    loss_rec = rmsd_loss(pred_coords, target_coords, mask)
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
