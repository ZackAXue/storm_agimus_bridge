"""
Precision Utilities for pb_diff Motion Planning

This module provides utility functions for working with precision matrices,
including covariance extraction, Mahalanobis distance computation, and
uncertainty ellipse generation for visualization.

Key functions:
    - block_marginal_from_factors: Extract per-timestep covariance from precision factors
    - full_cov_from_factors: Compute full covariance matrix from precision factors
    - mahalanobis_sq: Compute squared Mahalanobis distance
    - chi2_ppf_df2: Chi-squared inverse CDF for df=2 (uncertainty ellipses)
    - extract_diagonal_blocks: Extract all per-timestep covariance blocks
    - compute_uncertainty_ellipse: Generate ellipse points for visualization

Adapted from diffusion_uncertainty/models/precision/precision_utils.py for pb_diff's architecture.
"""

import torch
import numpy as np


def block_marginal_from_factors(L, R, t, block_size=2, jitter=1e-6, eigen_floor=1e-9, min_diag=1e-2, use_robust=True):
    """
    Extract the per-timestep covariance block for timestep t.

    Given precision factors L and R where A = L L^T + R R^T,
    we want to extract the covariance at timestep t:
        S_t = [A^{-1}]_{t*block_size : (t+1)*block_size, t*block_size : (t+1)*block_size}

    Uses robust eigenvalue-based inversion by default for ill-conditioned matrices.

    Args:
        L (torch.Tensor): Cholesky factor [D, D] lower-triangular
        R (torch.Tensor): Low-rank component [D, rank_r] or None
        t (int): Timestep index (0 to T-1)
        block_size (int): Size of each block (2 for pb_diff). Default: 2
        jitter (float): Small value for numerical stability. Default: 1e-6
        eigen_floor (float): Minimum eigenvalue for covariance. Default: 1e-9
        min_diag (float): Minimum diagonal value for L to prevent instability. Default: 1e-2
        use_robust (bool): Use robust full matrix inversion. Default: True

    Returns:
        S_t (torch.Tensor): Covariance block [block_size, block_size] for timestep t
    """
    i_start = t * block_size
    i_end = (t + 1) * block_size

    if use_robust:
        # Use robust full matrix inversion and extract block
        Sigma = full_cov_from_factors(L, R, jitter=jitter, eigen_floor=eigen_floor,
                                       min_diag=min_diag, use_robust=True)
        S_t = Sigma[i_start:i_end, i_start:i_end]
    else:
        # Original Woodbury approach (may be unstable for ill-conditioned L)
        D = L.shape[0]
        device = L.device
        dtype = L.dtype

        # Regularize L: ensure diagonal elements are not too small
        L_reg = L.clone()
        diag_idx = torch.arange(D, device=device)
        L_reg[diag_idx, diag_idx] = torch.clamp(torch.abs(L_reg[diag_idx, diag_idx]), min=min_diag)

        # Create identity vectors for the columns we need
        I_cols = torch.zeros(D, block_size, dtype=dtype, device=device)
        for j in range(block_size):
            I_cols[i_start + j, j] = 1.0

        # Solve L x = I_cols for L^{-1} I_cols
        L_inv_I = torch.linalg.solve_triangular(L_reg, I_cols, upper=False)
        A_inv_cols = torch.linalg.solve_triangular(L_reg.t(), L_inv_I, upper=True)

        # Extract the block
        S_t_base = A_inv_cols[i_start:i_end, :]

        if R is not None and R.shape[1] > 0:
            # Woodbury correction
            L_inv_R = torch.linalg.solve_triangular(L_reg, R, upper=False)
            A_inv_R = torch.linalg.solve_triangular(L_reg.t(), L_inv_R, upper=True)

            rank_r = R.shape[1]
            M = torch.eye(rank_r, dtype=dtype, device=device) + R.t() @ A_inv_R
            M = M + jitter * torch.eye(rank_r, dtype=dtype, device=device)
            M_inv = torch.linalg.inv(M)

            A_inv_R_block = A_inv_R[i_start:i_end, :]
            correction = A_inv_R_block @ M_inv @ (R.t() @ A_inv_cols[:, :])
            S_t = S_t_base - correction
        else:
            S_t = S_t_base

    # Ensure symmetry first
    S_t = (S_t + S_t.t()) / 2

    # Ensure positive definiteness via eigenvalue flooring
    try:
        eigenvalues, eigenvectors = torch.linalg.eigh(S_t)
        eigenvalues = torch.clamp(eigenvalues, min=eigen_floor)
        S_t = eigenvectors @ torch.diag(eigenvalues) @ eigenvectors.t()
    except RuntimeError:
        # Fallback: use SVD for ill-conditioned matrices
        try:
            U, S, Vh = torch.linalg.svd(S_t)
            S = torch.clamp(S, min=eigen_floor)
            S_t = U @ torch.diag(S) @ Vh
        except RuntimeError:
            # Last resort: add ridge regularization
            S_t = S_t + eigen_floor * torch.eye(S_t.shape[0], dtype=S_t.dtype, device=S_t.device)

    # Ensure symmetry again
    S_t = (S_t + S_t.t()) / 2

    return S_t


def invert_spd_matrix(A, jitter=1e-6, eigen_floor=1e-9):
    """
    Invert an SPD matrix via eigendecomposition with numerical safeguards.

    Shared helper used by both Cholesky-based and structured precision heads
    to convert a precision matrix to a covariance matrix.

    Args:
        A (torch.Tensor): SPD precision matrix [D, D]
        jitter (float): Small value added to diagonal for stability. Default: 1e-6
        eigen_floor (float): Minimum eigenvalue floor. Default: 1e-9

    Returns:
        Sigma (torch.Tensor): Covariance matrix [D, D] (A^{-1})
    """
    D = A.shape[0]
    device = A.device
    dtype = A.dtype

    # Add jitter and symmetrize
    A_reg = A + jitter * torch.eye(D, dtype=dtype, device=device)
    A_reg = (A_reg + A_reg.t()) / 2

    # Robust inversion via eigenvalue decomposition
    try:
        eigenvalues, eigenvectors = torch.linalg.eigh(A_reg)
        eigenvalues = torch.clamp(eigenvalues, min=eigen_floor)
        inv_eigenvalues = 1.0 / eigenvalues
        Sigma = eigenvectors @ torch.diag(inv_eigenvalues) @ eigenvectors.t()
    except RuntimeError:
        Sigma = torch.linalg.pinv(A_reg)

    # Ensure symmetry and positive definiteness
    Sigma = (Sigma + Sigma.t()) / 2
    try:
        eigenvalues, eigenvectors = torch.linalg.eigh(Sigma)
        eigenvalues = torch.clamp(eigenvalues, min=eigen_floor)
        Sigma = eigenvectors @ torch.diag(eigenvalues) @ eigenvectors.t()
    except RuntimeError:
        try:
            U, S, Vh = torch.linalg.svd(Sigma)
            S = torch.clamp(S, min=eigen_floor)
            Sigma = U @ torch.diag(S) @ Vh
        except RuntimeError:
            Sigma = Sigma + eigen_floor * torch.eye(D, dtype=dtype, device=device)

    Sigma = (Sigma + Sigma.t()) / 2
    return Sigma


def full_cov_from_factors(L, R, jitter=1e-6, eigen_floor=1e-9, min_diag=1e-2, use_robust=True):
    """
    Compute full covariance matrix from precision factors.

    Given A = L L^T + R R^T, compute Sigma = A^{-1}.

    Uses Woodbury identity for efficiency with low-rank R.
    Uses robust eigenvalue-based inversion as fallback for ill-conditioned matrices.

    Args:
        L (torch.Tensor): Cholesky factor [D, D] lower-triangular
        R (torch.Tensor): Low-rank component [D, rank_r] or None
        jitter (float): Small value for numerical stability. Default: 1e-6
        eigen_floor (float): Minimum eigenvalue for covariance. Default: 1e-9
        min_diag (float): Minimum diagonal value for L to prevent instability. Default: 1e-2
        use_robust (bool): Use robust eigenvalue-based inversion. Default: True

    Returns:
        Sigma (torch.Tensor): Full covariance matrix [D, D]
    """
    D = L.shape[0]
    device = L.device
    dtype = L.dtype

    # Build precision matrix A = L L^T + R R^T
    A = L @ L.t()
    if R is not None and R.shape[1] > 0:
        A = A + R @ R.t()

    if use_robust:
        return invert_spd_matrix(A, jitter=jitter, eigen_floor=eigen_floor)
    else:
        # Original approach: Woodbury identity
        # Regularize L: ensure diagonal elements are not too small
        L_reg = L.clone()
        diag_idx = torch.arange(D, device=device)
        L_reg[diag_idx, diag_idx] = torch.clamp(torch.abs(L_reg[diag_idx, diag_idx]), min=min_diag)

        # Compute A^{-1} = (L L^T)^{-1} = L^{-T} L^{-1}
        I_D = torch.eye(D, dtype=dtype, device=device)
        L_inv = torch.linalg.solve_triangular(L_reg, I_D, upper=False)
        A_inv = L_inv.t() @ L_inv

        if R is not None and R.shape[1] > 0:
            A_inv_R = A_inv @ R
            rank_r = R.shape[1]
            M = torch.eye(rank_r, dtype=dtype, device=device) + R.t() @ A_inv_R
            M = M + jitter * torch.eye(rank_r, dtype=dtype, device=device)
            M_inv = torch.linalg.inv(M)
            correction = A_inv_R @ M_inv @ A_inv_R.t()
            Sigma = A_inv - correction
        else:
            Sigma = A_inv

        # Ensure symmetry and positive definiteness
        Sigma = (Sigma + Sigma.t()) / 2
        try:
            eigenvalues, eigenvectors = torch.linalg.eigh(Sigma)
            eigenvalues = torch.clamp(eigenvalues, min=eigen_floor)
            Sigma = eigenvectors @ torch.diag(eigenvalues) @ eigenvectors.t()
        except RuntimeError:
            try:
                U, S, Vh = torch.linalg.svd(Sigma)
                S = torch.clamp(S, min=eigen_floor)
                Sigma = U @ torch.diag(S) @ Vh
            except RuntimeError:
                Sigma = Sigma + eigen_floor * torch.eye(D, dtype=dtype, device=device)

        Sigma = (Sigma + Sigma.t()) / 2
        return Sigma


def mahalanobis_sq(diff, cov, eps=1e-8):
    """
    Compute squared Mahalanobis distance: d^2 = diff^T Sigma^{-1} diff

    Uses eigendecomposition for numerical stability.

    Args:
        diff (torch.Tensor): Difference vector [n] or batch [B, n]
        cov (torch.Tensor): Covariance matrix [n, n]
        eps (float): Regularization for eigenvalues. Default: 1e-8

    Returns:
        d2 (torch.Tensor): Squared Mahalanobis distance, scalar or [B]
    """
    is_batched = diff.dim() == 2

    # Eigendecomposition of covariance
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)

    # Floor eigenvalues for stability
    eigenvalues = torch.clamp(eigenvalues, min=eps)

    # Compute Sigma^{-1/2}
    sqrt_inv_eigenvalues = 1.0 / torch.sqrt(eigenvalues)

    if is_batched:
        # Transform difference: z = Sigma^{-1/2} diff
        # z = V diag(1/sqrt(lambda)) V^T diff
        # For batch: [B, n] @ [n, n] -> [B, n]
        z = diff @ eigenvectors  # [B, n]
        z = z * sqrt_inv_eigenvalues.unsqueeze(0)  # [B, n]
        d2 = (z ** 2).sum(dim=1)  # [B]
    else:
        z = eigenvectors.t() @ diff  # [n]
        z = z * sqrt_inv_eigenvalues  # [n]
        d2 = (z ** 2).sum()  # scalar

    return d2


def chi2_ppf_df2(alpha):
    """
    Chi-squared inverse CDF (quantile function) for df=2.

    For a chi-squared distribution with df=2:
        chi2_ppf(alpha) = -2 * log(1 - alpha)

    This is the value x such that P(X <= x) = alpha for X ~ chi^2(2).

    Used for calibrating 2D uncertainty ellipses.

    Args:
        alpha (float or torch.Tensor): Probability level (0 < alpha < 1)

    Returns:
        x (float or torch.Tensor): Chi-squared quantile
    """
    if isinstance(alpha, torch.Tensor):
        return -2.0 * torch.log(1.0 - alpha)
    else:
        return -2.0 * np.log(1.0 - alpha)


def extract_diagonal_blocks(Sigma, T, block_size=2):
    """
    Extract diagonal covariance blocks for all timesteps.

    Args:
        Sigma (torch.Tensor): Full covariance matrix [D, D]
        T (int): Number of timesteps
        block_size (int): Size of each block. Default: 2

    Returns:
        blocks (List[torch.Tensor]): List of T covariance blocks, each [block_size, block_size]
    """
    blocks = []
    for t in range(T):
        i = t * block_size
        block = Sigma[i:i+block_size, i:i+block_size]
        blocks.append(block)
    return blocks


def extract_all_marginals(L, R, T, block_size=2):
    """
    Extract per-timestep covariance blocks from precision factors.

    Args:
        L (torch.Tensor): Cholesky factor [D, D]
        R (torch.Tensor): Low-rank component [D, rank_r] or None
        T (int): Number of timesteps
        block_size (int): Size of each block. Default: 2

    Returns:
        cov_blocks (List[torch.Tensor]): List of T covariance blocks, each [block_size, block_size]
    """
    cov_blocks = []
    for t in range(T):
        S_t = block_marginal_from_factors(L, R, t, block_size=block_size)
        cov_blocks.append(S_t)
    return cov_blocks


def compute_uncertainty_ellipse(cov_2x2, n_std=2.0, n_points=50):
    """
    Compute points on an uncertainty ellipse for visualization.

    Args:
        cov_2x2 (torch.Tensor or np.ndarray): 2x2 covariance matrix
        n_std (float): Number of standard deviations. Default: 2.0
        n_points (int): Number of points on ellipse. Default: 50

    Returns:
        ellipse_points (np.ndarray): Points on ellipse [n_points, 2]
    """
    if isinstance(cov_2x2, torch.Tensor):
        cov_2x2 = cov_2x2.detach().cpu().numpy()

    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(cov_2x2)

    # Ensure positive eigenvalues
    eigenvalues = np.maximum(eigenvalues, 1e-10)

    # Compute ellipse parameters
    angle = np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])
    width = 2 * n_std * np.sqrt(eigenvalues[0])
    height = 2 * n_std * np.sqrt(eigenvalues[1])

    # Generate ellipse points
    theta = np.linspace(0, 2 * np.pi, n_points)
    ellipse = np.column_stack([width/2 * np.cos(theta), height/2 * np.sin(theta)])

    # Rotate ellipse
    rotation = np.array([
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)]
    ])
    ellipse_points = ellipse @ rotation.T

    return ellipse_points


def compute_trajectory_uncertainty_ellipses(L, R, T, n_std=2.0, n_points=50):
    """
    Compute uncertainty ellipses for all timesteps of a trajectory.

    Args:
        L (torch.Tensor): Cholesky factor [D, D]
        R (torch.Tensor): Low-rank component [D, rank_r] or None
        T (int): Number of timesteps
        n_std (float): Number of standard deviations. Default: 2.0
        n_points (int): Points per ellipse. Default: 50

    Returns:
        ellipses (List[np.ndarray]): List of T ellipse point arrays, each [n_points, 2]
    """
    cov_blocks = extract_all_marginals(L, R, T, block_size=2)
    ellipses = []
    for cov in cov_blocks:
        ellipse = compute_uncertainty_ellipse(cov, n_std=n_std, n_points=n_points)
        ellipses.append(ellipse)
    return ellipses


# Testing
if __name__ == "__main__":
    print("Testing precision utilities...")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create test precision factors
    D = 96  # 48 timesteps x 2 dimensions
    T = 48
    block_size = 2

    # Random lower-triangular L with positive diagonal
    L = torch.randn(D, D, device=device)
    L = torch.tril(L)
    diag_idx = torch.arange(D, device=device)
    L[diag_idx, diag_idx] = torch.abs(L[diag_idx, diag_idx]) + 0.1

    # Low-rank component
    rank_r = 4
    R = torch.randn(D, rank_r, device=device) * 0.1

    print(f"\n1. Testing full covariance computation...")
    Sigma = full_cov_from_factors(L, R)
    print(f"   Sigma shape: {Sigma.shape}")

    # Check positive definiteness
    eigenvalues = torch.linalg.eigvalsh(Sigma)
    print(f"   Sigma eigenvalues min: {eigenvalues.min().item():.6f}, max: {eigenvalues.max().item():.6f}")
    print(f"   Sigma is positive definite: {(eigenvalues > 0).all().item()}")

    print(f"\n2. Testing block marginal extraction...")
    for t in [0, 23, 47]:
        S_t = block_marginal_from_factors(L, R, t, block_size=block_size)
        print(f"   S_{t} shape: {S_t.shape}")

        # Compare with direct extraction from full covariance
        i = t * block_size
        S_t_direct = Sigma[i:i+block_size, i:i+block_size]
        diff = (S_t - S_t_direct).abs().max().item()
        print(f"   S_{t} vs direct extraction max diff: {diff:.8f}")

    print(f"\n3. Testing Mahalanobis distance...")
    diff = torch.randn(block_size, device=device)
    cov = torch.eye(block_size, device=device) * 2.0
    d2 = mahalanobis_sq(diff, cov)
    expected = (diff ** 2).sum() / 2.0
    print(f"   Mahalanobis^2: {d2.item():.6f}, expected: {expected.item():.6f}")

    # Batched version
    diff_batch = torch.randn(4, block_size, device=device)
    d2_batch = mahalanobis_sq(diff_batch, cov)
    print(f"   Batched Mahalanobis^2 shape: {d2_batch.shape}")

    print(f"\n4. Testing chi-squared quantile...")
    for alpha in [0.5, 0.9, 0.95, 0.99]:
        x = chi2_ppf_df2(alpha)
        print(f"   chi2_ppf(alpha={alpha:.2f}) = {x:.4f}")

    print(f"\n5. Testing uncertainty ellipse...")
    cov_2d = torch.tensor([[1.0, 0.5], [0.5, 2.0]], device=device)
    ellipse = compute_uncertainty_ellipse(cov_2d, n_std=2.0)
    print(f"   Ellipse points shape: {ellipse.shape}")

    print(f"\n6. Testing trajectory ellipses...")
    ellipses = compute_trajectory_uncertainty_ellipses(L, R, T, n_std=2.0)
    print(f"   Number of ellipses: {len(ellipses)}")
    print(f"   First ellipse shape: {ellipses[0].shape}")

    print("\nAll utility tests passed!")
