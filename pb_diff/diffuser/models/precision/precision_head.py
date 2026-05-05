"""
Precision Head for pb_diff Motion Planning

This module implements a neural network that predicts precision matrices (inverse covariances)
for pb_diff's trajectory predictions using a block-tridiagonal Cholesky factorization structure.

Architecture:
    - Input: Trajectory [B, H, 2] or [B, D] (flattened)
    - Context: Wall encoding [B, wall_embed_dim] + optional start/end positions
    - Trajectory Encoder: Optional Conv1D encoder to capture local trajectory patterns
    - Output: Cholesky factors L [B, D, D] (lower triangular) + low-rank R [B, D, rank_r]
    - Precision matrix: A = L L^T + R R^T

Block Structure (adapted for 2D positions):
    - Diagonal blocks: 2×2 matrices (one per timestep) with 3 parameters each
      (2 diagonal elements + 1 lower-triangular element)
    - Off-diagonal blocks: 2×2 matrices connecting consecutive timesteps (4 parameters each)
    - Low-rank tail: D × rank_r matrix for long-range temporal correlations

Adapted from diffusion_uncertainty/models/precision/precision_head.py for pb_diff's architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrajEncoder(nn.Module):
    """
    Conv1D encoder for trajectory conditioning.

    Processes trajectory [B, H, 2] to extract local spatial patterns
    that inform uncertainty estimation.

    Args:
        horizon (int): Number of timesteps. Default: 48
        hidden_dim (int): Output dimension. Default: 256
        channels (list): Conv1D channel progression. Default: [32, 64, 128]
    """

    def __init__(self, horizon=48, hidden_dim=256, channels=None):
        super().__init__()

        if channels is None:
            channels = [32, 64, 128]

        self.horizon = horizon
        self.hidden_dim = hidden_dim

        # Conv1D layers: (B, 2, H) -> (B, C, H) -> ... -> (B, 128, H)
        layers = []
        in_channels = 2  # x, y coordinates
        for out_channels in channels:
            layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU(),
            ])
            in_channels = out_channels

        self.conv_layers = nn.Sequential(*layers)

        # Global average pooling + FC to hidden_dim
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(channels[-1], hidden_dim)

    def forward(self, traj):
        """
        Args:
            traj: Trajectory [B, H, 2]

        Returns:
            feat: Encoded features [B, hidden_dim]
        """
        # Reshape to (B, 2, H) for Conv1d
        x = traj.transpose(1, 2)  # [B, 2, H]

        # Apply conv layers
        x = self.conv_layers(x)  # [B, 128, H]

        # Global average pool and FC
        x = self.pool(x).squeeze(-1)  # [B, 128]
        x = self.fc(x)  # [B, hidden_dim]

        return x


class PBDiffPrecisionHead(nn.Module):
    """
    Neural network that predicts precision matrix factors for pb_diff trajectory uncertainty.

    Uses block-tridiagonal Cholesky decomposition to efficiently parameterize
    precision matrices while maintaining positive definiteness.

    Supports two interfaces:
    1. Simple: forward(traj_flat, wall_embed) - for compatibility with training script
    2. Extended: forward(traj, wall_feat, start_pos, end_pos) - for full conditioning

    Args:
        D (int): Total trajectory dimension (H × 2). Default: 96 (48 timesteps × 2D)
        T (int): Number of timesteps. Default: 48
        wall_embed_dim (int): Dimension of wall encoding. Default: 64 (from ViT1D)
        hidden_dim (int): Hidden layer width. Default: 256
        use_low_rank (bool): Whether to use low-rank tail for long-range correlations. Default: True
        rank_r (int): Rank of low-rank component. Default: 4
        eps (float): Small constant for numerical stability on diagonal. Default: 3e-3
        use_wall_cond (bool): Whether to use wall conditioning. Default: True
        cond_mode (str): Conditioning mode: 'concat' or 'film'. Default: 'concat'
        diag_activation (str): Activation for diagonal: 'softplus', 'exp', or 'log_precision'. Default: 'log_precision'
        diag_min (float): Minimum diagonal value for 'exp' activation. Default: 0.1
        diag_max (float): Maximum diagonal value for 'exp' activation. Default: 100.0
        lambda_min (float): Base scale for log-precision parameterization. Default: 0.01
        markov_order (int): Markov order for L's banded structure. Default: 1 (tridiagonal).
            markov_order=2 gives pentadiagonal, markov_order=3 gives heptadiagonal, etc.
            markov_order=-1 gives full lower triangular (no Markov assumption).
    """

    def __init__(
        self,
        D=96,
        T=48,
        wall_embed_dim=64,
        hidden_dim=256,
        use_low_rank=True,
        rank_r=4,
        eps=3e-3,
        use_wall_cond=True,
        cond_mode='concat',
        diag_activation='log_precision',
        diag_min=0.1,
        diag_max=100.0,
        lambda_min=0.01,
        markov_order=1,
        # Raw wall coordinates (bypasses ViT1D embedding bottleneck)
        use_raw_wall_coords=False,
        num_walls=21,
        wall_coord_dim=3,
        # Legacy parameter name support
        wall_dim=None,
    ):
        super().__init__()

        # Handle legacy parameter name
        if wall_dim is not None:
            wall_embed_dim = wall_dim

        # Dimensions
        self.D = D
        self.T = T
        self.block_size = D // T  # observation_dim per timestep (2 for Maze2D, 7 for Kuka)
        assert D == T * self.block_size, f"D={D} must equal T={T} × block_size={self.block_size}"

        # Architecture settings
        self.wall_embed_dim = wall_embed_dim
        self.hidden_dim = hidden_dim
        self.use_low_rank = use_low_rank
        self.rank_r = rank_r
        self.eps = eps
        self.use_wall_cond = use_wall_cond
        self.cond_mode = cond_mode
        self.diag_activation = diag_activation
        self.diag_min = diag_min
        self.diag_max = diag_max
        self.lambda_min = lambda_min
        # Handle full L case: -1 means all connections (equivalent to T-1)
        if markov_order == -1:
            self.markov_order = T - 1  # Full lower triangular
        else:
            self.markov_order = markov_order
            assert markov_order >= 1, f"markov_order must be >= 1 or -1 (full), got {markov_order}"
            assert markov_order < T, f"markov_order must be < T={T}, got {markov_order}"

        # Raw wall coordinates settings (bypasses ViT1D embedding bottleneck)
        self.use_raw_wall_coords = use_raw_wall_coords
        self.num_walls = num_walls
        self.wall_coord_dim = wall_coord_dim
        self.raw_wall_dim = num_walls * wall_coord_dim if use_raw_wall_coords else 0

        # Input dimension: traj + raw_wall_coords (if enabled) + wall_embed (if concat mode)
        if use_wall_cond and cond_mode == 'concat':
            input_dim = D + wall_embed_dim + self.raw_wall_dim
        else:
            input_dim = D + self.raw_wall_dim

        # Backbone MLP
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # FiLM conditioning (if using film mode)
        if use_wall_cond and cond_mode == 'film':
            self.film_generator = nn.Sequential(
                nn.Linear(wall_embed_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 2 * hidden_dim)  # scale and shift
            )
        else:
            self.film_generator = None

        # Output heads for Cholesky factors
        bs = self.block_size
        # Diagonal blocks: Each bs×bs lower-triangular block has bs*(bs+1)/2 parameters
        self.diag_params_per_block = bs * (bs + 1) // 2
        self.out_diag = nn.Linear(hidden_dim, self.diag_params_per_block * T)

        # Off-diagonal blocks: Each bs×bs dense block has bs*bs parameters
        # For markov_order=k, we have k bands:
        #   band 1 (t->t-1): T-1 blocks
        #   band 2 (t->t-2): T-2 blocks
        #   ...
        #   band k (t->t-k): T-k blocks
        self.offdiag_params_per_block = bs * bs
        if T > 1 and self.markov_order >= 1:
            num_offdiag_params = self.offdiag_params_per_block * sum(T - i for i in range(1, self.markov_order + 1))
            self.out_sub = nn.Linear(hidden_dim, num_offdiag_params)
        else:
            self.out_sub = None

        # Low-rank component: R matrix [D × rank_r]
        if use_low_rank and rank_r > 0:
            self.out_R = nn.Linear(hidden_dim, D * rank_r)
        else:
            self.out_R = None

    def forward(self, traj, wall_embed=None, wall_locations=None, start_pos=None, end_pos=None):
        """
        Forward pass: Predict Cholesky factors L and R from input trajectories.

        Supports two calling conventions:
        1. forward(traj_flat, wall_embed) - traj is [B, D] flattened
        2. forward(traj, wall_feat, start_pos, end_pos) - traj is [B, H, 2]

        Args:
            traj (torch.Tensor): Trajectories [B, H, 2] or flattened [B, D]
            wall_embed (torch.Tensor): Wall encoding [B, wall_embed_dim]
            wall_locations (torch.Tensor, optional): Raw wall coordinates [B, num_walls * wall_coord_dim]
            start_pos (torch.Tensor, optional): Start position [B, 2] (unused, for compatibility)
            end_pos (torch.Tensor, optional): End position [B, 2] (unused, for compatibility)

        Returns:
            L_batch (torch.Tensor): Batched L matrices [B, D, D] lower-triangular
            R_batch (torch.Tensor or None): Batched R matrices [B, D, rank_r] or None
        """
        # Handle both [B, H, 2] and [B, D] input formats
        if traj.dim() == 3:
            B = traj.shape[0]
            traj_flat = traj.reshape(B, -1)  # [B, D]
        else:
            B = traj.shape[0]
            traj_flat = traj  # Already [B, D]

        device = traj.device
        dtype = traj.dtype

        # Build input list
        inputs = [traj_flat]

        # Add raw wall coordinates if enabled (bypasses ViT1D embedding bottleneck)
        if self.use_raw_wall_coords and wall_locations is not None:
            wall_raw = wall_locations.reshape(B, -1)  # [B, num_walls * wall_coord_dim]
            inputs.append(wall_raw)

        # Add wall embedding if using concat mode
        if self.use_wall_cond and wall_embed is not None and self.cond_mode == 'concat':
            inputs.append(wall_embed)

        x = torch.cat(inputs, dim=-1)

        # Process through backbone
        h = self.backbone(x)  # [B, hidden_dim]

        # Apply FiLM conditioning if enabled
        if self.film_generator is not None and wall_embed is not None:
            film_params = self.film_generator(wall_embed)  # [B, 2*hidden_dim]
            gamma, beta = film_params.chunk(2, dim=-1)
            h = h * (1 + gamma) + beta

        # Get parameters for Cholesky blocks
        diag_params = self.out_diag(h)  # [B, diag_params_per_block * T]
        sub_params = self.out_sub(h) if self.out_sub is not None else None  # [B, num_offdiag_params]
        R_params = self.out_R(h) if self.out_R is not None else None  # [B, D*rank_r]

        # Split sub_params into bands for markov_order > 1
        band_params_list = None
        if sub_params is not None:
            band_params_list = []
            offset = 0
            for k in range(1, self.markov_order + 1):
                num_blocks = self.T - k  # Number of blocks in band k
                num_params = self.offdiag_params_per_block * num_blocks
                band_k = sub_params[:, offset:offset + num_params]
                band_params_list.append(band_k)
                offset += num_params

        # Build L matrices (vectorized for efficiency)
        L_batch = self._build_L_batch(diag_params, band_params_list, B, device, dtype)

        # Build R matrices
        if R_params is not None:
            R_batch = R_params.view(B, self.D, self.rank_r)  # [B, D, rank_r]
        else:
            R_batch = None

        return L_batch, R_batch

    def _build_L_batch(self, diag_params, band_params_list, B, device, dtype):
        """
        Build batched L matrices from parameters.

        Args:
            diag_params: [B, diag_params_per_block * T] diagonal block parameters
            band_params_list: List of [B, offdiag_params_per_block*(T-k)] tensors for each band k, or None
            B: Batch size
            device: torch device
            dtype: torch dtype

        Returns:
            L_batch: [B, D, D] lower-triangular matrices
        """
        L_batch = torch.zeros(B, self.D, self.D, dtype=dtype, device=device)
        bs = self.block_size
        npp = self.diag_params_per_block  # params per diagonal block

        # Fill diagonal blocks (vectorized over batch)
        for t in range(self.T):
            block_params = diag_params[:, npp*t : npp*(t+1)]  # [B, npp]

            # First bs params are diagonal elements (ensure positive)
            raw_diag = block_params[:, :bs]  # [B, bs]
            if self.diag_activation == 'exp':
                activated_diag = torch.exp(raw_diag).clamp(min=self.diag_min, max=self.diag_max)
            elif self.diag_activation == 'log_precision':
                activated_diag = torch.sqrt(
                    self.lambda_min * torch.exp(raw_diag.clamp(max=15.0))
                )
            else:  # softplus
                activated_diag = F.softplus(raw_diag) + self.eps

            # Remaining params are lower-triangular off-diagonal elements
            offdiag = block_params[:, bs:]  # [B, bs*(bs-1)//2]

            i = bs * t
            # Fill diagonal elements
            for d in range(bs):
                L_batch[:, i+d, i+d] = activated_diag[:, d]

            # Fill lower-triangular off-diagonal elements
            idx = 0
            for row in range(1, bs):
                for col in range(row):
                    L_batch[:, i+row, i+col] = offdiag[:, idx]
                    idx += 1

        # Fill off-diagonal bands (band k connects timestep t to t-k)
        if band_params_list is not None:
            opp = self.offdiag_params_per_block  # params per off-diagonal block
            for k, band_params in enumerate(band_params_list, start=1):
                num_blocks = self.T - k
                for block_idx in range(num_blocks):
                    t = block_idx + k  # timestep (row block)
                    block_slice = band_params[:, opp*block_idx : opp*(block_idx+1)]  # [B, bs*bs]
                    i = bs * t              # row block index
                    j = bs * block_idx      # col block index (t - k)
                    for row in range(bs):
                        for col in range(bs):
                            L_batch[:, i+row, j+col] = block_slice[:, row*bs + col]

        return L_batch


def temporal_smoothness_penalty(R, block_size=2):
    """
    Compute temporal smoothness penalty for low-rank component R.

    Penalizes large differences between consecutive timesteps in R,
    encouraging smooth temporal evolution of uncertainty.

    Args:
        R (torch.Tensor): Low-rank matrix [D, rank_r] or None
        block_size (int): Observation dimension per timestep. Default: 2

    Returns:
        float: Smoothness penalty (0 if R is None)
    """
    if R is None:
        return 0.0

    D, rank_r = R.shape
    T = D // block_size

    loss = 0.0
    for k in range(rank_r):
        col = R[:, k].view(T, block_size)
        diff = col[1:] - col[:-1]  # [T-1, block_size]
        loss += (diff ** 2).sum()

    return loss / (rank_r * max(1, T - 1))


def temporal_smoothness_penalty_batch(R_batch, block_size=2):
    """
    Compute temporal smoothness penalty for batched low-rank component R.

    Vectorized version of temporal_smoothness_penalty for batch processing.

    Args:
        R_batch (torch.Tensor): Batched low-rank matrices [B, D, rank_r] or None
        block_size (int): Observation dimension per timestep. Default: 2

    Returns:
        torch.Tensor: Scalar smoothness penalty (0 if R_batch is None)
    """
    if R_batch is None:
        return torch.tensor(0.0)

    B, D, rank_r = R_batch.shape
    T = D // block_size

    if T <= 1:
        return torch.tensor(0.0, device=R_batch.device, dtype=R_batch.dtype)

    # Reshape to [B, T, block_size, rank_r] for temporal processing
    R_reshaped = R_batch.view(B, T, block_size, rank_r)

    # Compute differences between consecutive timesteps
    diff = R_reshaped[:, 1:, :, :] - R_reshaped[:, :-1, :, :]

    # Sum squared differences and normalize
    loss = (diff ** 2).sum() / (B * rank_r * (T - 1))

    return loss


def diagonal_variation_penalty_batch(L_batch, T=48, block_size=2, mode='inverse_variance'):
    """
    Compute penalty for low variation in L diagonal elements across timesteps.

    Encourages the precision head to output different precision values
    at different timesteps (non-uniform ellipses).

    Args:
        L_batch (torch.Tensor): Batched L matrices [B, D, D]
        T (int): Number of timesteps. Default: 48
        block_size (int): Block size (2 for 2D). Default: 2
        mode (str): 'inverse_variance' or 'negative_variance'. Default: 'inverse_variance'

    Returns:
        loss (torch.Tensor): Scalar penalty (lower = more variation)
    """
    B, D, _ = L_batch.shape

    # Extract diagonal elements [B, D]
    diag_idx = torch.arange(D, device=L_batch.device)
    L_diag = L_batch[:, diag_idx, diag_idx]  # [B, D]

    # Reshape to [B, T, block_size] to separate timesteps
    L_diag_reshaped = L_diag.view(B, T, block_size)

    # Compute per-timestep precision proxy (sum of squares of diagonal elements)
    # This represents the "precision strength" at each timestep
    per_timestep_precision = (L_diag_reshaped ** 2).sum(dim=-1)  # [B, T]

    # Compute variance across timesteps (per sample)
    var_per_sample = per_timestep_precision.var(dim=1)  # [B]
    mean_var = var_per_sample.mean()

    if mode == 'inverse_variance':
        # Penalize low variance: loss = 1 / (var + eps)
        eps = 1e-6
        loss = 1.0 / (mean_var + eps)
    else:
        # Negative variance: loss = -var (gradient descent increases variance)
        loss = -mean_var

    return loss


def trace_variation_penalty_batch(L_batch, R_batch, T=48, block_size=2,
                                   mode='inverse_variance', jitter=1e-6, eigen_floor=1e-9):
    """
    Compute penalty for low variation in ACTUAL covariance traces across timesteps.

    This measures real ellipse sizes by computing Σ = (L L^T + R R^T)^{-1}
    and extracting per-timestep covariance block traces.

    Unlike diagonal_variation_penalty_batch which only looks at L diagonal elements,
    this function computes the full covariance matrix and measures actual ellipse sizes.

    Args:
        L_batch (torch.Tensor): Batched L matrices [B, D, D]
        R_batch (torch.Tensor): Batched R matrices [B, D, rank_r] or None
        T (int): Number of timesteps. Default: 48
        block_size (int): Block size (2 for 2D). Default: 2
        mode (str): 'inverse_variance', 'negative_variance', or 'cv'. Default: 'inverse_variance'
        jitter (float): Numerical stability jitter. Default: 1e-6
        eigen_floor (float): Minimum eigenvalue. Default: 1e-9

    Returns:
        loss (torch.Tensor): Scalar penalty (lower = more variation)
    """
    B, D, _ = L_batch.shape
    device = L_batch.device
    dtype = L_batch.dtype

    # Compute per-timestep traces for each sample in batch
    all_traces = []

    for b in range(B):
        L = L_batch[b]
        R = R_batch[b] if R_batch is not None else None

        # Build precision matrix A = L L^T + R R^T
        A = L @ L.t()
        if R is not None and R.shape[0] > 0:
            A = A + R @ R.t()

        # Add jitter for numerical stability
        A = A + jitter * torch.eye(D, dtype=dtype, device=device)
        A = (A + A.t()) / 2  # Symmetrize

        # Compute Σ = A^{-1} via eigendecomposition
        eigenvalues, eigenvectors = torch.linalg.eigh(A)
        eigenvalues = torch.clamp(eigenvalues, min=eigen_floor)
        inv_eigenvalues = 1.0 / eigenvalues
        Sigma = eigenvectors @ torch.diag(inv_eigenvalues) @ eigenvectors.t()

        # Extract per-timestep traces
        traces = []
        for t in range(T):
            i = t * block_size
            # Trace of block_size x block_size covariance block = sum of diagonal elements
            trace_t = sum(Sigma[i+d, i+d] for d in range(block_size))
            traces.append(trace_t)

        all_traces.append(torch.stack(traces))  # [T]

    traces_batch = torch.stack(all_traces)  # [B, T]

    # Compute variance across timesteps (per sample)
    var_per_sample = traces_batch.var(dim=1)  # [B]
    mean_var = var_per_sample.mean()

    if mode == 'inverse_variance':
        # Penalize low variance: loss = 1/(var + eps)
        loss = 1.0 / (mean_var + 1e-6)
    elif mode == 'negative_variance':
        # Gradient descent minimizes, so this increases variance
        loss = -mean_var
    elif mode == 'cv':
        # Coefficient of variation: std/mean (more robust)
        mean_trace = traces_batch.mean(dim=1)
        std_trace = traces_batch.std(dim=1)
        cv = std_trace / (mean_trace + 1e-6)
        loss = 1.0 / (cv.mean() + 1e-6)
    else:
        loss = 1.0 / (mean_var + 1e-6)

    return loss


# Example usage and testing
if __name__ == "__main__":
    print("Testing PBDiffPrecisionHead module...")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create precision head
    D = 96  # 48 timesteps × 2 dimensions
    T = 48
    wall_embed_dim = 64

    print("\n1. Testing precision head with concat conditioning...")
    head = PBDiffPrecisionHead(
        D=D, T=T, wall_embed_dim=wall_embed_dim, hidden_dim=256,
        use_low_rank=True, rank_r=4, use_wall_cond=True, cond_mode='concat'
    ).to(device)
    total_params = sum(p.numel() for p in head.parameters())
    print(f"   Total parameters: {total_params:,}")

    # Create dummy inputs
    batch_size = 4
    traj = torch.randn(batch_size, T, 2, device=device)
    wall_embed = torch.randn(batch_size, wall_embed_dim, device=device)
    start_pos = torch.randn(batch_size, 2, device=device)
    end_pos = torch.randn(batch_size, 2, device=device)

    # Forward pass - returns batched tensors [B, D, D] and [B, D, rank_r]
    L_batch, R_batch = head(traj, wall_embed, start_pos, end_pos)
    print(f"   L_batch shape: {L_batch.shape}")
    print(f"   R_batch shape: {R_batch.shape if R_batch is not None else 'None'}")

    # Check L is lower-triangular (for first sample)
    L0 = L_batch[0]
    upper_triangle = torch.triu(L0, diagonal=1)
    print(f"\n2. L[0] is lower-triangular: {torch.allclose(upper_triangle, torch.zeros_like(upper_triangle))}")

    # Check diagonal elements are positive
    diag_elements = torch.diag(L0)
    print(f"   L[0] diagonal elements all positive: {(diag_elements > 0).all().item()}")
    print(f"   L[0] diagonal min: {diag_elements.min().item():.6f}, max: {diag_elements.max().item():.6f}")

    # Compute precision matrix for first sample
    A = L0 @ L0.t()
    if R_batch is not None:
        R0 = R_batch[0]
        A = A + R0 @ R0.t()

    # Check precision matrix is positive definite
    eigenvalues = torch.linalg.eigvalsh(A)
    print(f"\n3. Precision matrix A[0] is positive definite: {(eigenvalues > 0).all().item()}")
    print(f"   A[0] eigenvalues min: {eigenvalues.min().item():.6f}, max: {eigenvalues.max().item():.6f}")

    # Test smoothness penalty (single sample)
    if R_batch is not None:
        R0 = R_batch[0]
        smooth_penalty = temporal_smoothness_penalty(R0)
        print(f"\n4. Temporal smoothness penalty (single): {smooth_penalty.item():.6f}")

        # Test batch smoothness penalty
        batch_smooth_penalty = temporal_smoothness_penalty_batch(R_batch)
        print(f"   Temporal smoothness penalty (batch): {batch_smooth_penalty.item():.6f}")

    # Test with FiLM conditioning
    print("\n5. Testing with FiLM conditioning...")
    head_film = PBDiffPrecisionHead(
        D=D, T=T, wall_embed_dim=wall_embed_dim, hidden_dim=256,
        use_low_rank=True, rank_r=4, use_wall_cond=True, cond_mode='film'
    ).to(device)
    L_batch2, R_batch2 = head_film(traj, wall_embed, start_pos, end_pos)
    print(f"   L_batch shape: {L_batch2.shape}")

    # Test backward pass
    print("\n6. Testing backward pass...")
    loss = L_batch.sum()
    if R_batch is not None:
        loss = loss + temporal_smoothness_penalty_batch(R_batch)
    loss.backward()
    print("   Backward pass successful!")

    print("\nAll tests passed!")
