"""
Hessian-Vector Product (HVP) Computation for pb_diff Precision Head Training

This module implements the computation of Hessian-Vector Products (HVP) using
pb_diff's DDPM score function. The HVP is used to train the precision head
via self-consistency with the learned score function.

Key equation:
    h = nabla_x (score(x) . u)  where score = nabla_x log p(x)

For DDPM (predict_epsilon=True):
    score(x_t, t) = -epsilon(x_t, t) / sqrt(1 - alpha_bar_t)

This gives the Hessian-vector product: h = H.u where H = nabla^2_x log p(x)

The precision head learns to approximate the negative Hessian (precision matrix):
    A approx -H

Adapted from diffusion_uncertainty/models/precision/hvp.py for pb_diff's DDPM architecture.
"""

import math
import torch
import torch.nn as nn

from ..helpers import extract
from .structured_head import StructuredPBDiffPrecisionHead


# =============================================================================
# Sigma to Timestep Conversion
# =============================================================================

def sigma_to_timestep(sigma, alphas_cumprod, device=None):
    """
    Convert noise level sigma to the corresponding diffusion timestep.

    For DDPM: sigma = sqrt(1 - alpha_bar_t)
    So we find t such that sqrt(1 - alpha_bar_t) is closest to sigma.

    Args:
        sigma (float): Noise level
        alphas_cumprod (torch.Tensor): Cumulative product of alphas [n_timesteps]
        device: Target device

    Returns:
        t (int): Corresponding diffusion timestep
    """
    if device is None:
        device = alphas_cumprod.device

    # sigma = sqrt(1 - alpha_bar_t)
    # target_alpha_bar = 1 - sigma^2
    target_alpha_bar = 1 - sigma ** 2

    # Find closest timestep
    diffs = (alphas_cumprod - target_alpha_bar).abs()
    t = diffs.argmin().item()

    return t


# =============================================================================
# Markov-Aware Structured Probe Generation
# =============================================================================

def generate_within_timestep_probes(t, T, D, device, dtype, block_size=2):
    """
    Generate within-timestep diagonal block probes for timestep t.

    These probes constrain the block_size × block_size diagonal block of
    the precision matrix at timestep t.

    For block_size=d, generates:
        - d axis-aligned probes: e_{t,i} for i=0..d-1
        - (d-1) adjacent-pair sum probes: (e_{t,i} + e_{t,i+1})/sqrt(2)
        - (d-1) adjacent-pair diff probes: (e_{t,i} - e_{t,i+1})/sqrt(2)
    Total: 3*d - 2 probes (4 for d=2, 19 for d=7)

    Args:
        t (int): Timestep index (0-indexed, 0 <= t < T)
        T (int): Total number of timesteps (e.g., 48)
        D (int): Total dimension (T * block_size)
        device: torch device
        dtype: torch dtype
        block_size (int): Observation dimension per timestep. Default: 2

    Returns:
        probes (torch.Tensor): [3*block_size-2, D] tensor of unit-normalized probes
    """
    assert 0 <= t < T, f"Timestep {t} out of range [0, {T})"
    bs = block_size
    assert D == bs * T, f"Dimension mismatch: D={D} != block_size*T={bs*T}"

    n_probes = 3 * bs - 2
    probes = torch.zeros(n_probes, D, device=device, dtype=dtype)
    sqrt2_inv = 1.0 / (2.0 ** 0.5)
    base = bs * t

    # Axis-aligned probes: e_{t,i}
    for i in range(bs):
        probes[i, base + i] = 1.0

    # Adjacent-pair sum/diff probes
    pidx = bs
    for i in range(bs - 1):
        probes[pidx, base + i] = sqrt2_inv
        probes[pidx, base + i + 1] = sqrt2_inv
        pidx += 1
        probes[pidx, base + i] = sqrt2_inv
        probes[pidx, base + i + 1] = -sqrt2_inv
        pidx += 1

    return probes


def generate_neighbor_timestep_probes(t, T, D, device, dtype, include_cross_probes=False, block_size=2):
    """
    Generate neighbor-timestep probes for the (t, t+1) off-diagonal band block.

    For each dimension i, generates sum/diff probes between timesteps t and t+1:
        (e_{t,i} + e_{t+1,i}) / sqrt(2)  and  (e_{t,i} - e_{t+1,i}) / sqrt(2)
    Total: 2 * block_size probes (4 for block_size=2, 14 for block_size=7)

    Args:
        t (int): First timestep index (0 <= t < T-1)
        T (int): Total number of timesteps
        D (int): Total dimension
        device: torch device
        dtype: torch dtype
        include_cross_probes (bool): Ignored for block_size > 2. Default: False
        block_size (int): Observation dimension per timestep. Default: 2

    Returns:
        probes (torch.Tensor): [2*block_size, D] tensor of unit-normalized probes
    """
    assert 0 <= t < T - 1, f"Timestep {t} out of range [0, {T-1}) for neighbor probes"
    bs = block_size
    assert D == bs * T, f"Dimension mismatch: D={D} != block_size*T={bs*T}"

    num_probes = 2 * bs
    probes = torch.zeros(num_probes, D, device=device, dtype=dtype)
    sqrt2_inv = 1.0 / (2.0 ** 0.5)

    base_t = bs * t
    base_tp1 = bs * (t + 1)

    # Same-dimension sum/diff probes for each dimension i
    for i in range(bs):
        # Sum: (e_{t,i} + e_{t+1,i}) / sqrt(2)
        probes[2 * i, base_t + i] = sqrt2_inv
        probes[2 * i, base_tp1 + i] = sqrt2_inv
        # Diff: (e_{t,i} - e_{t+1,i}) / sqrt(2)
        probes[2 * i + 1, base_t + i] = sqrt2_inv
        probes[2 * i + 1, base_tp1 + i] = -sqrt2_inv

    return probes


def sample_markov_aware_probes(T, D, K_diag, K_band, device, dtype, include_cross_probes=False, block_size=2):
    """
    Sample Markov-aware structured probes for HVP loss.

    This function implements the probe sampling schedule:
    1. Randomly sample K_diag timesteps for within-timestep probes
    2. Randomly sample K_band neighbor pairs (t, t+1) for neighbor probes

    The structured probes concentrate supervision on the degrees of freedom
    represented by the block-tridiagonal precision matrix class.

    Args:
        T (int): Number of timesteps (e.g., 48)
        D (int): Total dimension (T * block_size)
        K_diag (int): Number of timesteps to sample for diagonal (within-timestep) probes
        K_band (int): Number of neighbor pairs to sample for band (neighbor) probes
        device: torch device
        dtype: torch dtype
        include_cross_probes (bool): Include cross-axis probes in band probes. Default: False
        block_size (int): Observation dimension per timestep. Default: 2

    Returns:
        probes (torch.Tensor): [N_total, D] tensor of all sampled probes
        probe_info (dict): Metadata
    """
    all_probes = []
    sampled_diag_timesteps = []
    sampled_band_pairs = []

    # Sample within-timestep probes
    if K_diag > 0:
        K_diag_actual = min(K_diag, T)
        diag_indices = torch.randperm(T, device=device)[:K_diag_actual]
        sampled_diag_timesteps = diag_indices.tolist()

        for t_idx in sampled_diag_timesteps:
            probes_t = generate_within_timestep_probes(t_idx, T, D, device, dtype, block_size=block_size)
            all_probes.append(probes_t)

    # Sample neighbor-timestep probes
    if K_band > 0:
        K_band_actual = min(K_band, T - 1)
        band_indices = torch.randperm(T - 1, device=device)[:K_band_actual]
        sampled_band_pairs = [(t.item(), t.item() + 1) for t in band_indices]

        for t, _ in sampled_band_pairs:
            probes_pair = generate_neighbor_timestep_probes(
                t, T, D, device, dtype, include_cross_probes=include_cross_probes, block_size=block_size
            )
            all_probes.append(probes_pair)

    # Concatenate all probes
    if len(all_probes) > 0:
        probes = torch.cat(all_probes, dim=0)
    else:
        probes = torch.empty(0, D, device=device, dtype=dtype)

    # Compute counts
    probes_per_diag = 3 * block_size - 2
    n_diag_probes = len(sampled_diag_timesteps) * probes_per_diag
    probes_per_band = 2 * block_size
    n_band_probes = len(sampled_band_pairs) * probes_per_band

    probe_info = {
        'sampled_diag_timesteps': sampled_diag_timesteps,
        'sampled_band_pairs': sampled_band_pairs,
        'n_diag_probes': n_diag_probes,
        'n_band_probes': n_band_probes,
        'total_probes': n_diag_probes + n_band_probes,
    }

    return probes, probe_info


# =============================================================================
# Global DCT Probes - Smooth Temporal Modes
# =============================================================================

# Module-level cache for global probes
_GLOBAL_PROBE_CACHE = {}


def dct_mode(T: int, k: int, device, dtype):
    """
    Generate DCT-II temporal mode weights for mode index k.

    The DCT-II formula:
        w^{(k)}_t = cos(π * k * (t + 0.5) / T), for t = 0, ..., T-1

    Args:
        T (int): Number of timesteps
        k (int): Mode index (k=0 is DC/constant mode)
        device: torch device
        dtype: torch dtype

    Returns:
        w (torch.Tensor): [T] temporal weights
    """
    t = torch.arange(T, device=device, dtype=dtype)
    if k == 0:
        return torch.ones(T, device=device, dtype=dtype)
    return torch.cos(math.pi * k * (t + 0.5) / T)


def build_dct_probe(w: torch.Tensor, axis: str, eps: float = 1e-12, block_size: int = 2):
    """
    Build and L2-normalize a probe from temporal weights and spatial axis.

    The probe vector u ∈ R^(block_size * T) is constructed by placing w_t
    into the appropriate dimension slots at each timestep.

    Args:
        w (torch.Tensor): [T] temporal weights
        axis (str): Spatial axis direction:
            - "x" or "0": dimension 0
            - "y" or "1": dimension 1
            - "xy": (dim0 + dim1)/√2
            - "xy_neg": (dim0 - dim1)/√2
            - "2", "3", ...: higher dimension indices
        eps (float): Epsilon for numerical stability in normalization
        block_size (int): Observation dimension per timestep. Default: 2

    Returns:
        u (torch.Tensor): [block_size * T] unit-normalized probe vector
    """
    T = w.shape[0]
    bs = block_size
    u = torch.zeros(bs * T, device=w.device, dtype=w.dtype)
    sqrt2_inv = 1.0 / math.sqrt(2.0)

    if axis == "x" or axis == "0":
        u[0::bs] = w
    elif axis == "y" or axis == "1":
        u[1::bs] = w
    elif axis == "xy":
        u[0::bs] = w * sqrt2_inv
        u[1::bs] = w * sqrt2_inv
    elif axis == "xy_neg":
        u[0::bs] = w * sqrt2_inv
        u[1::bs] = -w * sqrt2_inv
    elif axis.isdigit():
        dim_idx = int(axis)
        if dim_idx < bs:
            u[dim_idx::bs] = w
        else:
            raise ValueError(f"axis '{axis}' exceeds block_size={bs}")
    else:
        raise ValueError(f"Unsupported axis '{axis}' for block_size={bs}")
    return u / (u.norm(p=2) + eps)


def get_global_dct_probes(T: int, ks=(0, 1, 2), axes=("x", "y"),
                          device=None, dtype=torch.float32, block_size: int = 2):
    """
    Get cached DCT global probes for trajectory-wide supervision.

    Creates a bank of deterministic probes that emphasize smooth global
    temporal patterns (low-frequency DCT modes) combined with spatial structure.

    Args:
        T (int): Number of timesteps (e.g., 48)
        ks (tuple): DCT mode indices to include (default: (0, 1, 2) for DC + 2 low-freq)
        axes (tuple): Spatial axes to probe ("x", "y", "xy", "xy_neg", or "0"-"6" for dim indices)
        device: torch device
        dtype: torch dtype
        block_size (int): Observation dimension per timestep. Default: 2

    Returns:
        probes (torch.Tensor): [P, block_size*T] where P = len(ks) * len(axes)
    """
    cache_key = (T, tuple(ks), tuple(axes), str(device), dtype, block_size)
    if cache_key not in _GLOBAL_PROBE_CACHE:
        probes = []
        for k in ks:
            w = dct_mode(T, k, device, dtype)
            for ax in axes:
                probes.append(build_dct_probe(w, ax, block_size=block_size))
        _GLOBAL_PROBE_CACHE[cache_key] = torch.stack(probes, dim=0)
    return _GLOBAL_PROBE_CACHE[cache_key]


# =============================================================================
# HVP Computation from DDPM Score
# =============================================================================

def hvp_from_pbdiff(diffusion_model, x0, walls_loc, cond, sigma, u, curvature_floor=0.0, cfg_w=None):
    """
    Compute Hessian-Vector Product using pb_diff's DDPM score function.

    For precision head training, we compute:
        h = nabla_x (score(x; t) . u)

    For DDPM: score(x_t, t) = -epsilon(x_t, t) / sqrt(1 - alpha_bar_t)

    The result approximates the Hessian-vector product: h approx H.u
    where H = nabla^2_x log p(x) is the Hessian of the log-density.

    Args:
        diffusion_model (GaussianDiffusionPB): pb_diff's trained diffusion model
        x0 (torch.Tensor): Clean trajectories [B, H, 2] (normalized)
        walls_loc (torch.Tensor): Wall locations [B, num_walls*3]
        cond (dict): Conditioning dict with start/end positions {0: start, H-1: end}
        sigma (float): Noise level (converts to timestep t)
        u (torch.Tensor): Probe vector [B, H, 2]
        curvature_floor (float): Regularization parameter delta. Default: 0.0
        cfg_w (float): CFG guidance weight. If None or 0, uses conditional only. Default: None

    Returns:
        h (torch.Tensor): HVP result [B, H, 2]
    """
    diffusion_model.eval()

    B, H, D = x0.shape  # D=2 for 2D positions
    device = x0.device
    dtype = x0.dtype

    # Convert sigma to timestep
    t_idx = sigma_to_timestep(sigma, diffusion_model.alphas_cumprod, device)
    t = torch.full((B,), t_idx, device=device, dtype=torch.long)

    # Prepare inputs for gradient computation
    x0_flat = x0.reshape(B, -1).detach().clone().requires_grad_(True)  # [B, H*2]
    x0_shaped = x0_flat.view(B, H, D)  # [B, H, 2]

    # Get start/end for conditioning
    start_pos = cond.get(0, None)
    end_pos = cond.get(H - 1, None)

    # Forward pass through model to get epsilon
    if cfg_w is not None and cfg_w > 0:
        # CFG mode: compute both conditional and unconditional epsilon
        # Unconditional: zero out walls AND start/end (matching notebook approach)
        walls_uncond = torch.zeros_like(walls_loc)
        start_uncond = torch.zeros_like(start_pos) if start_pos is not None else None
        end_uncond = torch.zeros_like(end_pos) if end_pos is not None else None

        epsilon_uncond = diffusion_model.model(
            x0_shaped, cond, t, walls_uncond,
            start_pos=start_uncond, end_pos=end_uncond,
            use_dropout=False, force_dropout=False
        )

        # Conditional: use actual values
        epsilon_cond = diffusion_model.model(
            x0_shaped, cond, t, walls_loc,
            start_pos=start_pos, end_pos=end_pos,
            use_dropout=False, force_dropout=False
        )

        # CFG blend: epsilon = epsilon_uncond + w * (epsilon_cond - epsilon_uncond)
        epsilon = epsilon_uncond + cfg_w * (epsilon_cond - epsilon_uncond)
    else:
        # Non-CFG mode: single conditional forward pass
        epsilon = diffusion_model.model(
            x0_shaped, cond, t, walls_loc,
            start_pos=start_pos, end_pos=end_pos,
            use_dropout=False, force_dropout=False
        )  # [B, H, 2]

    # Compute score: score = -epsilon / sqrt(1 - alpha_bar_t)
    sqrt_one_minus_alpha = extract(
        diffusion_model.sqrt_one_minus_alphas_cumprod, t, x0_shaped.shape
    )
    score = -epsilon / sqrt_one_minus_alpha  # [B, H, 2]

    # Flatten score and u for dot product
    score_flat = score.reshape(B, -1)  # [B, H*2]
    u_flat = u.reshape(B, -1)  # [B, H*2]

    # Compute score . u (scalar sum over all elements)
    score_dot_u = (score_flat * u_flat).sum()

    # Compute gradient: h = nabla_x (score . u)
    # This is the Hessian-vector product: h = H.u
    h_flat = torch.autograd.grad(
        outputs=score_dot_u,
        inputs=x0_flat,
        create_graph=False,
        retain_graph=False
    )[0]  # [B, H*2]

    # Reshape back to [B, H, 2]
    h = h_flat.view(B, H, D)

    # Add curvature floor (damping regularization)
    if curvature_floor > 0.0:
        h = h + curvature_floor * u

    return h


def hvp_batch_from_pbdiff(diffusion_model, x0, walls_loc, cond, sigma, U, curvature_floor=0.0, cfg_w=None):
    """
    Compute Hessian-Vector Products for multiple probes in parallel.

    This is a parallelized version of hvp_from_pbdiff that processes
    all probes in a single batched forward pass for efficiency.

    Args:
        diffusion_model (GaussianDiffusionPB): pb_diff's trained diffusion model
        x0 (torch.Tensor): Clean trajectories [B, H, 2]
        walls_loc (torch.Tensor): Wall locations [B, num_walls*3]
        cond (dict): Conditioning dict with start/end positions
        sigma (float): Noise level
        U (torch.Tensor): Batched probe vectors [B, num_probes, D] where D = H*2
        curvature_floor (float): Regularization parameter. Default: 0.0
        cfg_w (float): CFG guidance weight. If None or 0, uses conditional only. Default: None

    Returns:
        H (torch.Tensor): Batched HVP results [B, num_probes, D]
    """
    diffusion_model.eval()

    B, num_probes, D_full = U.shape
    H = x0.shape[1]
    D = x0.shape[2]  # 2
    device = x0.device
    dtype = x0.dtype

    assert D_full == H * D, f"Dimension mismatch: U dim {D_full} != H*D = {H*D}"

    # Convert sigma to timestep
    t_idx = sigma_to_timestep(sigma, diffusion_model.alphas_cumprod, device)

    # Expand x0 for all probes: [B, H, 2] -> [B*num_probes, H, 2]
    x0_expanded = x0.unsqueeze(1).expand(-1, num_probes, -1, -1)  # [B, num_probes, H, 2]
    x0_expanded = x0_expanded.reshape(B * num_probes, H, D)
    x0_expanded = x0_expanded.detach().clone().requires_grad_(True)

    # Expand walls_loc: [B, wall_dim] -> [B*num_probes, wall_dim]
    walls_expanded = walls_loc.unsqueeze(1).expand(-1, num_probes, -1)
    walls_expanded = walls_expanded.reshape(B * num_probes, -1)

    # Expand conditioning
    start_pos = cond.get(0, None)
    end_pos = cond.get(H - 1, None)
    if start_pos is not None:
        start_pos_expanded = start_pos.unsqueeze(1).expand(-1, num_probes, -1)
        start_pos_expanded = start_pos_expanded.reshape(B * num_probes, -1)
        end_pos_expanded = end_pos.unsqueeze(1).expand(-1, num_probes, -1)
        end_pos_expanded = end_pos_expanded.reshape(B * num_probes, -1)
    else:
        start_pos_expanded = end_pos_expanded = None

    # Create expanded cond dict
    cond_expanded = {}
    for k, v in cond.items():
        if v is not None:
            v_expanded = v.unsqueeze(1).expand(-1, num_probes, -1)
            v_expanded = v_expanded.reshape(B * num_probes, -1)
            cond_expanded[k] = v_expanded

    # Timestep tensor
    t = torch.full((B * num_probes,), t_idx, device=device, dtype=torch.long)

    # Forward pass to get epsilon (with optional CFG)
    if cfg_w is not None and cfg_w > 0:
        # CFG mode: compute both conditional and unconditional epsilon
        # Unconditional: zero out walls AND start/end (matching notebook approach)
        walls_uncond = torch.zeros_like(walls_expanded)
        start_uncond = torch.zeros_like(start_pos_expanded) if start_pos_expanded is not None else None
        end_uncond = torch.zeros_like(end_pos_expanded) if end_pos_expanded is not None else None

        epsilon_uncond = diffusion_model.model(
            x0_expanded, cond_expanded, t, walls_uncond,
            start_pos=start_uncond, end_pos=end_uncond,
            use_dropout=False, force_dropout=False
        )

        # Conditional: use actual values
        epsilon_cond = diffusion_model.model(
            x0_expanded, cond_expanded, t, walls_expanded,
            start_pos=start_pos_expanded, end_pos=end_pos_expanded,
            use_dropout=False, force_dropout=False
        )

        # CFG blend: epsilon = epsilon_uncond + w * (epsilon_cond - epsilon_uncond)
        epsilon = epsilon_uncond + cfg_w * (epsilon_cond - epsilon_uncond)
    else:
        # Non-CFG mode: single conditional forward pass
        epsilon = diffusion_model.model(
            x0_expanded, cond_expanded, t, walls_expanded,
            start_pos=start_pos_expanded, end_pos=end_pos_expanded,
            use_dropout=False, force_dropout=False
        )  # [B*num_probes, H, 2]

    # Compute score
    sqrt_one_minus_alpha = extract(
        diffusion_model.sqrt_one_minus_alphas_cumprod, t, epsilon.shape
    )
    score = -epsilon / sqrt_one_minus_alpha  # [B*num_probes, H, 2]
    score_flat = score.reshape(B * num_probes, -1)  # [B*num_probes, D_full]

    # Flatten U for batched dot product
    U_flat = U.reshape(B * num_probes, D_full)  # [B*num_probes, D_full]

    # Compute score . U for each probe (sum over spatial dims only)
    score_dot_U = (score_flat * U_flat).sum(dim=-1)  # [B*num_probes]

    # Compute all HVPs in one backward pass
    # We need gradients w.r.t. x0_expanded
    x0_flat = x0_expanded.reshape(B * num_probes, -1)  # [B*num_probes, D_full]

    H_flat = torch.autograd.grad(
        outputs=score_dot_U.sum(),
        inputs=x0_expanded,
        create_graph=False,
        retain_graph=False
    )[0]  # [B*num_probes, H, 2]

    # Reshape to [B, num_probes, D_full]
    H_out = H_flat.reshape(B, num_probes, D_full)

    # Add curvature floor
    if curvature_floor > 0.0:
        H_out = H_out + curvature_floor * U

    return H_out


# =============================================================================
# Loss Computation
# =============================================================================

def compute_Au_batch(L_batch, R_batch, U, precision_ridge=0.0):
    """
    Compute A.U for batched probe vectors using batched matrix operations.

    A = L L^T + R R^T + precision_ridge * I

    Args:
        L_batch (torch.Tensor): Batched L matrices [B, D, D]
        R_batch (torch.Tensor or None): Batched R matrices [B, D, rank_r] or None
        U (torch.Tensor): Probe vectors [B, num_probes, D]
        precision_ridge (float): Ridge parameter. Default: 0.0

    Returns:
        AU (torch.Tensor): A.U results [B, num_probes, D]
    """
    B, num_probes, D = U.shape

    # U: [B, num_probes, D] -> U_t: [B, D, num_probes]
    U_t = U.transpose(1, 2)

    # Compute L L^T U using batched matmul
    # L^T @ U^T: [B, D, D] @ [B, D, num_probes] -> [B, D, num_probes]
    LtU = torch.bmm(L_batch.transpose(1, 2), U_t)
    # L @ (L^T @ U^T): [B, D, D] @ [B, D, num_probes] -> [B, D, num_probes]
    LLtU = torch.bmm(L_batch, LtU)
    AU = LLtU.transpose(1, 2)  # [B, num_probes, D]

    # Add low-rank component if present
    if R_batch is not None:
        # R^T @ U^T: [B, rank_r, D] @ [B, D, num_probes] -> [B, rank_r, num_probes]
        RtU = torch.bmm(R_batch.transpose(1, 2), U_t)
        # R @ (R^T @ U^T): [B, D, rank_r] @ [B, rank_r, num_probes] -> [B, D, num_probes]
        RRtU = torch.bmm(R_batch, RtU)
        AU = AU + RRtU.transpose(1, 2)

    # Add ridge
    if precision_ridge > 0:
        AU = AU + precision_ridge * U

    return AU  # [B, num_probes, D]


def compute_trace_loss(L_batch, R_batch, target_trace, precision_ridge=0.0):
    """
    Compute trace regularization loss: (tr(A) - target)^2

    tr(A) = tr(L L^T) + tr(R R^T) + D * precision_ridge
          = ||L||_F^2 + ||R||_F^2 + D * precision_ridge

    Args:
        L_batch (torch.Tensor): Batched L matrices [B, D, D]
        R_batch (torch.Tensor or None): Batched R matrices [B, D, rank_r] or None
        target_trace (float): Target trace value
        precision_ridge (float): Ridge parameter. Default: 0.0

    Returns:
        trace_loss (torch.Tensor): Scalar loss
        avg_trace (float): Average trace across batch
    """
    B, D, _ = L_batch.shape

    # ||L||_F^2 for each sample in batch: [B]
    trace_LLt = (L_batch ** 2).sum(dim=(1, 2))

    # ||R||_F^2 for each sample in batch: [B]
    if R_batch is not None:
        trace_RRt = (R_batch ** 2).sum(dim=(1, 2))
    else:
        trace_RRt = 0.0

    # Total trace per sample
    trace_A = trace_LLt + trace_RRt + D * precision_ridge  # [B]

    # Average trace
    avg_trace = trace_A.mean()
    trace_loss = (avg_trace - target_trace) ** 2

    return trace_loss, avg_trace.item()


def compute_precision_hvp_loss(
    precision_head,
    diffusion_model,
    trajectories,
    walls_loc,
    wall_embed,
    timesteps,
    sigma_evals=None,
    num_probes=16,
    use_markov_probes=True,
    K_diag=3,
    K_band=2,
    include_cross_probes=False,
    use_global_probes=False,
    global_dct_modes=(0, 1, 2),
    global_axes=("x", "y", "xy", "xy_neg"),
    curvature_floor=0.0,
    hvp_loss_type='mse',
    huber_delta=1.0,
    precision_ridge=0.0,
    trace_alpha=0.0,
    trace_target=None,
    c_norm=1,
    cfg_w=None,
    # SPD Regularization Parameters
    tau_shift_enabled=False,
    tau_shift_c=0.1,
    tau_shift_eps=0.0001,
    shrink_to_mean_enabled=False,
    shrink_to_mean_rho=0.001,
    shrink_to_mean_detach_mu=True,
    hessian_deviation_weighting=False,
    verbose=False,
):
    """
    Compute HVP self-consistency loss for training the pb_diff precision head.

    The loss enforces that the precision matrix A predicted by the head
    satisfies: A.u + H.u approx 0  (i.e., A approx -H)

    where H.u is computed via HVP from pb_diff's DDPM score function.

    This version uses parallelized probe computation for efficiency.

    Args:
        precision_head (PBDiffPrecisionHead): Precision head network
        diffusion_model (GaussianDiffusionPB): Trained pb_diff diffusion model
        trajectories (torch.Tensor): Clean trajectories [B, H, 2]
        walls_loc (torch.Tensor): Wall locations [B, num_walls*3]
        wall_embed (torch.Tensor): Wall embeddings [B, wall_embed_dim] from ViT1D
        timesteps (torch.Tensor): Diffusion timesteps [B] (unused, for interface compat)
        sigma_evals (list): List of sigma levels for HVP. Default: [0.02]
        num_probes (int): Number of random probes if not using Markov probes. Default: 16
        use_markov_probes (bool): Use structured Markov probes. Default: True
        K_diag (int): Number of timesteps for within-timestep probes. Default: 3
        K_band (int): Number of neighbor pairs for band probes. Default: 2
        include_cross_probes (bool): Include cross-axis probes in band. Default: False
        use_global_probes (bool): Use DCT global probes for trajectory-wide supervision. Default: False
        global_dct_modes (tuple): DCT mode indices (0=DC, 1,2=low-freq). Default: (0, 1, 2)
        global_axes (tuple): Spatial axes for global probes. Default: ("x", "y", "xy", "xy_neg")
        curvature_floor (float): HVP regularization. Default: 0.0
        hvp_loss_type (str): Loss type: 'mse' or 'huber'. Default: 'mse'
        huber_delta (float): Delta for Huber loss. Default: 1.0
        precision_ridge (float): Ridge parameter for precision matrix. Default: 0.0
        trace_alpha (float): Weight for trace regularization. Default: 0.0
        trace_target (float): Target trace value. Default: None
        c_norm (int): Normalization constant. Default: 1
        cfg_w (float): CFG guidance weight. If None or 0, uses conditional only. Default: None
        tau_shift_enabled (bool): Enable Tau Shift regularization to ensure PSD. Default: False
        tau_shift_c (float): Scale factor for Frobenius norm estimate. Default: 0.1
        tau_shift_eps (float): Floor value to prevent zero tau. Default: 0.0001
        shrink_to_mean_enabled (bool): Enable Shrink-to-Mean regularization. Default: False
        shrink_to_mean_rho (float): Shrinkage strength in [0, 1]. Default: 0.001
        shrink_to_mean_detach_mu (bool): Detach mu from gradient graph. Default: True
        verbose (bool): Print debug info. Default: False

    Returns:
        loss (torch.Tensor): Scalar loss value
        loss_dict (dict): Dictionary with detailed loss components
        L_batch (torch.Tensor): Batched L matrices [B, D, D] for caching
        R_batch (torch.Tensor or None): Batched R matrices [B, D, rank_r] for caching
    """
    B, H, D_per_step = trajectories.shape
    D_full = H * D_per_step  # Total dimension (e.g., 96 for 2D, 336 for 7D)
    device = trajectories.device
    dtype = trajectories.dtype
    T = H  # Number of timesteps
    obs_block_size = D_per_step  # observation dim per timestep

    # Default sigma_evals
    if sigma_evals is None:
        sigma_evals = [0.02]

    # Get precision factors from head (flattened trajectory + wall embedding + optional raw wall coords)
    traj_flat = trajectories.reshape(B, -1)  # [B, D_full]
    _is_structured = isinstance(precision_head, StructuredPBDiffPrecisionHead)
    if _is_structured:
        _structured_factors = precision_head(traj_flat, wall_embed, walls_loc)
        L_batch, R_batch = None, None
    else:
        _structured_factors = None
        L_batch, R_batch = precision_head(traj_flat, wall_embed, walls_loc)  # [B, D, D], [B, D, rank_r]

    # Generate probes
    if use_markov_probes:
        probes, probe_info = sample_markov_aware_probes(
            T=T, D=D_full, K_diag=K_diag, K_band=K_band,
            device=device, dtype=dtype,
            include_cross_probes=include_cross_probes,
            block_size=obs_block_size
        )
        actual_num_probes = probes.shape[0]
    else:
        # Generate random unit probes
        probes = torch.randn(num_probes, D_full, device=device, dtype=dtype)
        probes = probes / torch.norm(probes, dim=1, keepdim=True)
        actual_num_probes = num_probes
        probe_info = {
            'sampled_diag_timesteps': [],
            'sampled_band_pairs': [],
            'n_diag_probes': 0,
            'n_band_probes': 0,
            'total_probes': num_probes,
        }

    # Add DCT global probes if enabled
    n_global_probes = 0
    if use_global_probes:
        global_probes = get_global_dct_probes(
            T=T, ks=global_dct_modes, axes=global_axes,
            device=device, dtype=dtype, block_size=obs_block_size
        )  # [P, D_full] where P = len(ks) * len(axes)
        n_global_probes = global_probes.shape[0]

        if probes.shape[0] > 0:
            probes = torch.cat([probes, global_probes], dim=0)
        else:
            probes = global_probes
        actual_num_probes = probes.shape[0]

    if actual_num_probes == 0:
        # No probes generated, return zero loss
        zero_loss = torch.tensor(0.0, device=device, requires_grad=True)
        return zero_loss, {'hvp_loss': 0.0, 'num_probes': 0, 'cos_sim': 0.0, 'avg_trace': 0.0}, L_batch, R_batch

    # Expand probes to batch: [num_probes, D] -> [B, num_probes, D]
    U = probes.unsqueeze(0).expand(B, -1, -1)  # [B, num_probes, D_full]

    # Build conditioning dict for HVP computation
    # Extract start and end positions from trajectories
    start_pos = trajectories[:, 0, :]  # [B, 2]
    end_pos = trajectories[:, -1, :]  # [B, 2]
    cond = {0: start_pos, H - 1: end_pos}

    # Accumulate HVP loss over sigma levels
    total_hvp_loss = 0.0
    H_teacher_all = None

    for sigma in sigma_evals:
        # Parallelized HVP computation (with optional CFG)
        H_teacher = hvp_batch_from_pbdiff(
            diffusion_model, trajectories, walls_loc, cond, sigma, U,
            curvature_floor=curvature_floor, cfg_w=cfg_w
        )  # [B, num_probes, D_full]

        if H_teacher_all is None:
            H_teacher_all = H_teacher
        else:
            H_teacher_all = H_teacher_all + H_teacher

    # Average over sigma levels
    H_teacher_all = H_teacher_all / len(sigma_evals)

    # =========================================================================
    # Tau Shift: Estimate tau from Frobenius norm of H using Hutchinson estimator
    # tau = c * ||H||_F + eps, where ||H||_F^2 ≈ E[||Hu||^2]
    # This shifts the training target: A ≈ -H + tau*I (ensures PSD)
    # =========================================================================
    tau_per_sample = None
    if tau_shift_enabled:
        # ||Hu||^2 for each probe: [B, num_probes]
        Hu_sq_norms = (H_teacher_all ** 2).sum(dim=-1)
        # Hutchinson estimate: E[||Hu||^2] = ||H||_F^2
        H_frob_sq = Hu_sq_norms.mean(dim=1)  # [B]
        # tau = c * ||H||_F + eps
        tau_per_sample = tau_shift_c * torch.sqrt(H_frob_sq + 1e-12) + tau_shift_eps  # [B]

        if verbose:
            print(f"[DEBUG] Tau Shift ENABLED: c={tau_shift_c}, eps={tau_shift_eps}")
            print(f"[DEBUG]   tau: min={tau_per_sample.min().item():.6f}, "
                  f"max={tau_per_sample.max().item():.6f}, mean={tau_per_sample.mean().item():.6f}")

    # Compute A.U from precision factors
    if _is_structured:
        AU = precision_head.matvec_batch(_structured_factors, U)  # [B, num_probes, D_full]
        if precision_ridge > 0:
            AU = AU + precision_ridge * U
    else:
        AU = compute_Au_batch(L_batch, R_batch, U, precision_ridge=precision_ridge)  # [B, num_probes, D_full]

    # =========================================================================
    # Shrink-to-Mean: Pull eigenvalues toward mean for better conditioning
    # AU' = (1-rho)*AU + rho*mu*U, where mu = tr(A)/D is the mean eigenvalue
    # Trace estimated via Hutchinson: tr(A) ≈ D * mean(u^T A u) for unit probes
    # =========================================================================
    mu_per_sample = None
    if shrink_to_mean_enabled:
        # Reuse probes for trace estimation: u^T A u = (AU * U).sum(dim=-1)
        quadratic_forms = (AU * U).sum(dim=-1)  # [B, num_probes]
        # Hutchinson estimator: tr(A) = D * mean(u^T A u) for unit random u
        trace_A = quadratic_forms.mean(dim=1) * D_full  # [B]
        # Mean eigenvalue: mu = tr(A) / D
        mu_per_sample = trace_A / D_full  # [B]

        # Optionally detach mu from gradient computation to stabilize training
        if shrink_to_mean_detach_mu:
            mu_per_sample = mu_per_sample.detach()

        # Apply shrinkage: AU' = (1-rho)*AU + rho*mu*U
        mu_expanded = mu_per_sample.unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1]
        AU = (1 - shrink_to_mean_rho) * AU + shrink_to_mean_rho * mu_expanded * U

        if verbose:
            print(f"[DEBUG] Shrink-to-Mean ENABLED: rho={shrink_to_mean_rho}, detach_mu={shrink_to_mean_detach_mu}")
            print(f"[DEBUG]   mu: min={mu_per_sample.min().item():.4f}, "
                  f"max={mu_per_sample.max().item():.4f}, mean={mu_per_sample.mean().item():.4f}")

    # =========================================================================
    # Self-consistency loss: ||A.u + H.u - tau*u||^2 (with optional Tau Shift)
    # Without Tau Shift: A ≈ -H
    # With Tau Shift: A ≈ -H + tau*I
    # =========================================================================
    if tau_shift_enabled and tau_per_sample is not None:
        # tau_per_sample: [B] -> expand to [B, 1, 1] for broadcasting
        tau_expanded = tau_per_sample.unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1]
        # residual = AU + H - tau*U (since A ≈ -H + tau*I means AU ≈ -HU + tau*U)
        residual = AU + H_teacher_all - tau_expanded * U  # [B, num_probes, D_full]
    else:
        residual = AU + H_teacher_all  # [B, num_probes, D_full]

    if hvp_loss_type == 'huber':
        # Huber loss
        hvp_loss = nn.functional.smooth_l1_loss(
            residual, torch.zeros_like(residual),
            beta=huber_delta, reduction='mean'
        )
    elif hessian_deviation_weighting:
        # Strategy B: Hessian-deviation weighted MSE
        # Upweight samples whose Hessian deviates most from batch mean,
        # breaking gradient cancellation at collapsed minimum A = -E[H].
        per_sample_loss = (residual ** 2).sum(dim=-1).mean(dim=-1)  # [B]
        H_mean = H_teacher_all.mean(dim=0, keepdim=True).detach()  # [1, P, D]
        deviation = (H_teacher_all - H_mean).norm(dim=-1).mean(dim=-1)  # [B]
        weights = (deviation / (deviation.mean() + 1e-8)).detach()  # [B], normalized
        hvp_loss = (weights * per_sample_loss).mean()
    else:
        # MSE loss (default)
        hvp_loss = (residual ** 2).mean()

    # Apply c_norm normalization
    if c_norm > 1:
        hvp_loss = hvp_loss / c_norm

    # Compute metrics
    AU_flat = AU.reshape(B * actual_num_probes, -1)
    H_flat = H_teacher_all.reshape(B * actual_num_probes, -1)
    neg_H_flat = -H_flat

    # Cosine similarity between A.u and -H.u
    AU_norm = torch.norm(AU_flat, dim=1, keepdim=True)
    H_norm = torch.norm(H_flat, dim=1, keepdim=True)
    eps = 1e-8
    cos_sim = (AU_flat * neg_H_flat).sum(dim=1) / (AU_norm.squeeze(-1) * H_norm.squeeze(-1) + eps)
    avg_cos_sim = cos_sim.mean().item()

    # Magnitude ratio
    mag_ratio = (AU_norm.squeeze(-1) / (H_norm.squeeze(-1) + eps)).mean().item()

    # Trace computation
    if _is_structured:
        # For structured head, estimate trace from quadratic forms already computed
        # tr(A) ≈ D * mean(u^T A u) for unit random probes (Hutchinson estimator)
        _qf = (AU * U).sum(dim=-1)  # [B, num_probes]
        avg_trace = (_qf.mean() * D_full).item()
    else:
        _, avg_trace = compute_trace_loss(
            L_batch, R_batch, target_trace=trace_target if trace_target else 0.0,
            precision_ridge=precision_ridge
        )

    # Total loss with trace regularization
    total_loss = hvp_loss
    trace_loss_value = 0.0

    if trace_alpha > 0 and trace_target is not None:
        if _is_structured:
            # Hutchinson-based trace loss for structured head
            _trace_est = (AU * U).sum(dim=-1).mean(dim=1) * D_full  # [B]
            trace_loss = ((_trace_est - trace_target) ** 2).mean()
        else:
            trace_loss, _ = compute_trace_loss(
                L_batch, R_batch, target_trace=trace_target,
                precision_ridge=precision_ridge
            )
        trace_loss_value = trace_loss.item()
        total_loss = total_loss + trace_alpha * trace_loss

    if verbose:
        print(f"[DEBUG] H_teacher: min={H_teacher_all.min().item():.4f}, max={H_teacher_all.max().item():.4f}")
        print(f"[DEBUG] AU: min={AU.min().item():.4f}, max={AU.max().item():.4f}")
        print(f"[DEBUG] hvp_loss: {hvp_loss.item():.6f}")
        print(f"[DEBUG] cos_sim: {avg_cos_sim:.4f}")

    loss_dict = {
        'hvp_loss': hvp_loss.item(),
        'cos_sim': avg_cos_sim,
        'mag_ratio': mag_ratio,
        'avg_trace': avg_trace,
        'trace_loss': trace_loss_value,
        'num_probes': actual_num_probes,
        'K_diag': K_diag if use_markov_probes else 0,
        'K_band': K_band if use_markov_probes else 0,
        'n_diag_probes': probe_info.get('n_diag_probes', 0),
        'n_band_probes': probe_info.get('n_band_probes', 0),
        'n_global_probes': n_global_probes,
        # SPD Regularization metrics
        'tau': tau_per_sample.mean().item() if tau_per_sample is not None else 0.0,
        'mu': mu_per_sample.mean().item() if mu_per_sample is not None else 0.0,
    }

    if _is_structured:
        return total_loss, loss_dict, _structured_factors, None
    return total_loss, loss_dict, L_batch, R_batch


# Alias for backward compatibility
compute_pbdiff_precision_hvp_loss = compute_precision_hvp_loss


# =============================================================================
# Full Hessian Computation and Absolute Eigenvalue Transformation
# =============================================================================

def compute_full_hessian_batched(diffusion_model, x0, walls_loc, cond, sigma, curvature_floor=0.0, cfg_w=None):
    """
    Compute the full D×D Hessian matrix using identity probing.

    This function uses D identity probes (standard basis vectors e_i) to compute
    all D columns of the Hessian in parallel. The result is then symmetrized.

    For DDPM: H = nabla^2_x log p(x) is computed via D HVP calls.

    Args:
        diffusion_model (GaussianDiffusionPB): pb_diff's trained diffusion model
        x0 (torch.Tensor): Clean trajectories [B, H, 2] (normalized)
        walls_loc (torch.Tensor): Wall locations [B, num_walls*3]
        cond (dict): Conditioning dict with start/end positions {0: start, H-1: end}
        sigma (float): Noise level (converts to timestep t)
        curvature_floor (float): Regularization parameter delta. Default: 0.0
        cfg_w (float): CFG guidance weight. If None or 0, uses conditional only. Default: None

    Returns:
        H_full (torch.Tensor): Full Hessian matrices [B, D, D], symmetrized
    """
    diffusion_model.eval()

    B, H, D_per_step = x0.shape  # D_per_step=2
    D_full = H * D_per_step  # Total dimension (e.g., 96)
    device = x0.device
    dtype = x0.dtype

    # Create identity probes: I_{D×D} reshaped as [1, D, D] then broadcast to [B, D, D]
    identity_probes = torch.eye(D_full, device=device, dtype=dtype)  # [D, D]
    identity_probes = identity_probes.unsqueeze(0).expand(B, -1, -1)  # [B, D, D]

    # Compute all D HVPs in parallel using batched HVP function
    # Each "probe" is a column of the identity matrix
    H_columns = hvp_batch_from_pbdiff(
        diffusion_model, x0, walls_loc, cond, sigma, identity_probes,
        curvature_floor=curvature_floor, cfg_w=cfg_w
    )  # [B, D, D] - each row is H @ e_i = i-th column of H

    # H_columns[b, i, :] = H @ e_i = i-th column of H
    # So H_full = H_columns (already in correct shape)
    H_full = H_columns  # [B, D, D]

    # Symmetrize: H_sym = (H + H^T) / 2
    # This handles numerical asymmetry from autograd
    H_full = (H_full + H_full.transpose(1, 2)) / 2.0

    return H_full


def compute_abs_eigenvalue_hessian(H_full, eigenvalue_floor=1e-6):
    """
    Apply absolute eigenvalue transformation to make Hessian PSD.

    Given H, compute H_abs = V |Λ| V^T where H = V Λ V^T is the eigendecomposition.
    This ensures H_abs is positive semi-definite while preserving the eigenvector structure.

    Args:
        H_full (torch.Tensor): Full Hessian matrices [B, D, D] (should be symmetric)
        eigenvalue_floor (float): Floor for tiny eigenvalues to prevent numerical issues. Default: 1e-6

    Returns:
        H_abs (torch.Tensor): PSD Hessian matrices [B, D, D]
        eigenvalues_orig (torch.Tensor): Original eigenvalues [B, D] (for logging)
        eigenvalues_abs (torch.Tensor): Absolute eigenvalues [B, D] (for logging)
    """
    B, D, _ = H_full.shape
    device = H_full.device
    dtype = H_full.dtype

    # Eigendecomposition: H = V Λ V^T
    # eigh returns eigenvalues in ascending order
    eigenvalues, eigenvectors = torch.linalg.eigh(H_full)  # [B, D], [B, D, D]

    # Store original eigenvalues for logging
    eigenvalues_orig = eigenvalues.clone()

    # Apply absolute value transformation
    eigenvalues_abs = torch.abs(eigenvalues)  # [B, D]

    # Apply eigenvalue floor to prevent tiny values
    eigenvalues_abs = torch.clamp(eigenvalues_abs, min=eigenvalue_floor)

    # Reconstruct: H_abs = V @ diag(|Λ|) @ V^T
    # Efficiently: H_abs = V @ (|Λ|[:, :, None] * V^T) = (V * |Λ|[:, None, :]) @ V^T
    # Shape: V is [B, D, D], eigenvalues_abs is [B, D]
    V_scaled = eigenvectors * eigenvalues_abs.unsqueeze(1)  # [B, D, D] - scale columns of V
    H_abs = torch.bmm(V_scaled, eigenvectors.transpose(1, 2))  # [B, D, D]

    return H_abs, eigenvalues_orig, eigenvalues_abs


def compute_precision_full_hessian_loss(
    precision_head,
    diffusion_model,
    trajectories,
    walls_loc,
    wall_embed,
    timesteps,
    sigma_evals=None,
    curvature_floor=0.0,
    eigenvalue_floor=1e-6,
    precision_ridge=0.0,
    loss_type='frobenius',
    cfg_w=None,
    verbose=False,
):
    """
    Compute full Hessian loss for training the precision head.

    This function:
    1. Computes the full D×D Hessian matrix using identity probing
    2. Applies absolute eigenvalue transformation to get a PSD target
    3. Computes Frobenius norm loss between predicted A and H_abs

    The loss enforces: A ≈ H_abs where H_abs = V |Λ| V^T is the PSD-ified Hessian.

    Args:
        precision_head (PBDiffPrecisionHead): Precision head network
        diffusion_model (GaussianDiffusionPB): Trained pb_diff diffusion model
        trajectories (torch.Tensor): Clean trajectories [B, H, 2]
        walls_loc (torch.Tensor): Wall locations [B, num_walls*3]
        wall_embed (torch.Tensor): Wall embeddings [B, wall_embed_dim] from ViT1D
        timesteps (torch.Tensor): Diffusion timesteps [B] (unused, for interface compat)
        sigma_evals (list): List of sigma levels for HVP. Default: [0.02]
        curvature_floor (float): HVP regularization. Default: 0.0
        eigenvalue_floor (float): Floor for absolute eigenvalues. Default: 1e-6
        precision_ridge (float): Ridge parameter for precision matrix. Default: 0.0
        loss_type (str): Loss type: 'frobenius' or 'quadratic_form'. Default: 'frobenius'
        cfg_w (float): CFG guidance weight. If None or 0, uses conditional only. Default: None
        verbose (bool): Print debug info. Default: False

    Returns:
        loss (torch.Tensor): Scalar loss value
        loss_dict (dict): Dictionary with detailed loss components and metrics
        L_batch (torch.Tensor): Batched L matrices [B, D, D] for caching
        R_batch (torch.Tensor or None): Batched R matrices [B, D, rank_r] for caching
    """
    B, H, D_per_step = trajectories.shape  # D_per_step=2
    D_full = H * D_per_step  # Total dimension (96)
    device = trajectories.device
    dtype = trajectories.dtype

    # Default sigma_evals
    if sigma_evals is None:
        sigma_evals = [0.02]

    # Get precision factors from head (flattened trajectory + wall embedding + optional raw wall coords)
    traj_flat = trajectories.reshape(B, -1)  # [B, D_full]
    _is_structured = isinstance(precision_head, StructuredPBDiffPrecisionHead)
    if _is_structured:
        _structured_factors = precision_head(traj_flat, wall_embed, walls_loc)
        L_batch, R_batch = None, None
    else:
        _structured_factors = None
        L_batch, R_batch = precision_head(traj_flat, wall_embed, walls_loc)  # [B, D, D], [B, D, rank_r]

    # Build conditioning dict for HVP computation
    start_pos = trajectories[:, 0, :]  # [B, 2]
    end_pos = trajectories[:, -1, :]  # [B, 2]
    cond = {0: start_pos, H - 1: end_pos}

    # Compute full Hessian (average over sigma levels if multiple)
    H_full_all = None
    for sigma in sigma_evals:
        H_full = compute_full_hessian_batched(
            diffusion_model, trajectories, walls_loc, cond, sigma,
            curvature_floor=curvature_floor, cfg_w=cfg_w
        )  # [B, D, D]

        if H_full_all is None:
            H_full_all = H_full
        else:
            H_full_all = H_full_all + H_full

    # Average over sigma levels
    H_full_all = H_full_all / len(sigma_evals)

    # Apply absolute eigenvalue transformation to get PSD target
    # Note: We negate H because the score Hessian is typically negative definite
    # and we want A ≈ -H (precision ≈ negative Hessian)
    H_neg = -H_full_all  # [B, D, D]
    H_abs, eigenvalues_orig, eigenvalues_abs = compute_abs_eigenvalue_hessian(
        H_neg, eigenvalue_floor=eigenvalue_floor
    )  # H_abs is PSD target

    # Build predicted precision matrix
    if _is_structured:
        A_pred = precision_head.form_dense_precision(_structured_factors)  # [B, D, D]
    else:
        A_pred = torch.bmm(L_batch, L_batch.transpose(1, 2))  # [B, D, D]
        if R_batch is not None:
            A_pred = A_pred + torch.bmm(R_batch, R_batch.transpose(1, 2))
    if precision_ridge > 0:
        eye = torch.eye(D_full, device=device, dtype=dtype).unsqueeze(0)
        A_pred = A_pred + precision_ridge * eye

    # Compute loss
    if loss_type == 'frobenius':
        # Frobenius norm loss: ||A - H_abs||_F^2
        diff = A_pred - H_abs
        frob_loss = (diff ** 2).sum(dim=(1, 2)).mean()  # Average over batch
        loss = frob_loss
    elif loss_type == 'quadratic_form':
        # Alternative: Quadratic form loss using random probes
        # This is more memory efficient but less direct
        num_qf_probes = 32
        probes = torch.randn(B, num_qf_probes, D_full, device=device, dtype=dtype)
        probes = probes / torch.norm(probes, dim=-1, keepdim=True)

        # u^T A u vs u^T H_abs u
        Au = torch.bmm(A_pred, probes.transpose(1, 2))  # [B, D, num_probes]
        uAu = (probes * Au.transpose(1, 2)).sum(dim=-1)  # [B, num_probes]

        Hu = torch.bmm(H_abs, probes.transpose(1, 2))  # [B, D, num_probes]
        uHu = (probes * Hu.transpose(1, 2)).sum(dim=-1)  # [B, num_probes]

        qf_loss = ((uAu - uHu) ** 2).mean()
        loss = qf_loss
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    # Compute metrics
    # Eigenvalue statistics of predicted A
    A_eigenvalues = torch.linalg.eigvalsh(A_pred)  # [B, D]

    # Negative eigenvalue fraction in original Hessian (before abs)
    # eigenvalues_orig are from -H, so negative values in -H mean positive in H
    # We want fraction where H was negative definite (i.e., -H was positive)
    # Actually, let's report fraction of eigenvalues in -H that were negative
    neg_frac = (eigenvalues_orig < 0).float().mean().item()

    # Cosine similarity between flattened A and H_abs
    A_flat = A_pred.reshape(B, -1)
    H_flat = H_abs.reshape(B, -1)
    cos_sim = nn.functional.cosine_similarity(A_flat, H_flat, dim=-1).mean().item()

    # Trace
    avg_trace_A = A_pred.diagonal(dim1=1, dim2=2).sum(dim=1).mean().item()
    avg_trace_H = H_abs.diagonal(dim1=1, dim2=2).sum(dim=1).mean().item()

    if verbose:
        print(f"[DEBUG] Full Hessian mode")
        print(f"[DEBUG] H_neg eigenvalues: min={eigenvalues_orig.min().item():.4f}, "
              f"max={eigenvalues_orig.max().item():.4f}")
        print(f"[DEBUG] H_abs eigenvalues: min={eigenvalues_abs.min().item():.4f}, "
              f"max={eigenvalues_abs.max().item():.4f}")
        print(f"[DEBUG] A_pred eigenvalues: min={A_eigenvalues.min().item():.4f}, "
              f"max={A_eigenvalues.max().item():.4f}")
        print(f"[DEBUG] Negative eigenvalue fraction in -H: {neg_frac:.4f}")
        print(f"[DEBUG] Frobenius loss: {loss.item():.6f}")
        print(f"[DEBUG] Cosine similarity: {cos_sim:.4f}")

    loss_dict = {
        'hvp_loss': loss.item(),  # For compatibility with existing code
        'frob_loss': loss.item(),
        'cos_sim': cos_sim,
        'H_neg_eigenvalue_fraction': neg_frac,
        'H_orig_min_eigenvalue': eigenvalues_orig.min().item(),
        'H_orig_max_eigenvalue': eigenvalues_orig.max().item(),
        'H_abs_min_eigenvalue': eigenvalues_abs.min().item(),
        'H_abs_max_eigenvalue': eigenvalues_abs.max().item(),
        'A_min_eigenvalue': A_eigenvalues.min().item(),
        'A_max_eigenvalue': A_eigenvalues.max().item(),
        'avg_trace_A': avg_trace_A,
        'avg_trace_H': avg_trace_H,
        'avg_trace': avg_trace_A,  # For compatibility
        # Set unused fields for compatibility
        'mag_ratio': 0.0,
        'trace_loss': 0.0,
        'num_probes': D_full,  # We use D probes (identity)
        'K_diag': 0,
        'K_band': 0,
        'n_diag_probes': 0,
        'n_band_probes': 0,
        'n_global_probes': 0,
        'tau': 0.0,
        'mu': 0.0,
    }

    if _is_structured:
        return loss, loss_dict, _structured_factors, None
    return loss, loss_dict, L_batch, R_batch


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("Testing pb_diff HVP computation...")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Test probe generation
    T = 48
    D = 96

    print("\n1. Testing within-timestep probes...")
    probes_t5 = generate_within_timestep_probes(5, T, D, device, torch.float32)
    print(f"   Within-timestep probes shape: {probes_t5.shape}")
    assert probes_t5.shape == (4, D)

    print("\n2. Testing neighbor-timestep probes...")
    probes_pair = generate_neighbor_timestep_probes(10, T, D, device, torch.float32)
    print(f"   Neighbor probes shape: {probes_pair.shape}")
    assert probes_pair.shape == (4, D)

    print("\n3. Testing Markov probe sampling...")
    probes, info = sample_markov_aware_probes(
        T=T, D=D, K_diag=3, K_band=2,
        device=device, dtype=torch.float32
    )
    print(f"   Total probes: {probes.shape[0]}")
    print(f"   Probe info: {info}")

    # Check probes are unit normalized
    norms = torch.norm(probes, dim=1)
    print(f"   Probe norms min: {norms.min().item():.4f}, max: {norms.max().item():.4f}")

    print("\n4. Testing sigma to timestep conversion...")
    # Create dummy alphas_cumprod
    n_timesteps = 100
    betas = torch.linspace(0.0001, 0.02, n_timesteps)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0).to(device)

    sigma = 0.02
    t = sigma_to_timestep(sigma, alphas_cumprod, device)
    print(f"   sigma={sigma} -> t={t}")

    sigma = 0.5
    t = sigma_to_timestep(sigma, alphas_cumprod, device)
    print(f"   sigma={sigma} -> t={t}")

    print("\n5. Testing DCT global probes...")
    # Test dct_mode
    w0 = dct_mode(T, 0, device, torch.float32)
    w1 = dct_mode(T, 1, device, torch.float32)
    w2 = dct_mode(T, 2, device, torch.float32)
    print(f"   DCT mode k=0 (DC): all ones = {torch.allclose(w0, torch.ones(T, device=device))}")
    print(f"   DCT mode k=1 shape: {w1.shape}, range: [{w1.min().item():.4f}, {w1.max().item():.4f}]")
    print(f"   DCT mode k=2 shape: {w2.shape}, range: [{w2.min().item():.4f}, {w2.max().item():.4f}]")

    # Test build_dct_probe
    for axis in ["x", "y", "xy", "xy_neg"]:
        probe = build_dct_probe(w1, axis)
        norm = probe.norm().item()
        print(f"   Probe axis={axis}: shape={probe.shape}, norm={norm:.6f}")
        assert abs(norm - 1.0) < 1e-5, f"Probe not unit normalized: {norm}"

    # Test get_global_dct_probes
    global_probes = get_global_dct_probes(
        T=T, ks=(0, 1, 2), axes=("x", "y", "xy", "xy_neg"),
        device=device, dtype=torch.float32
    )
    expected_num = 3 * 4  # 3 modes * 4 axes
    print(f"   Global DCT probes shape: {global_probes.shape}")
    assert global_probes.shape == (expected_num, D), f"Expected ({expected_num}, {D}), got {global_probes.shape}"

    # Check all probes are unit normalized
    global_norms = torch.norm(global_probes, dim=1)
    print(f"   Global probe norms: min={global_norms.min().item():.6f}, max={global_norms.max().item():.6f}")
    assert torch.allclose(global_norms, torch.ones(expected_num, device=device), atol=1e-5)

    # Test caching (should return same tensor)
    global_probes_cached = get_global_dct_probes(
        T=T, ks=(0, 1, 2), axes=("x", "y", "xy", "xy_neg"),
        device=device, dtype=torch.float32
    )
    print(f"   Cache working: {global_probes is global_probes_cached}")
    assert global_probes is global_probes_cached, "Cache not working"

    print("\nAll HVP utility tests passed!")
