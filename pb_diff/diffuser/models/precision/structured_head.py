"""
Structured SPD Precision Head for pb_diff Motion Planning

Implements the structured parameterization:
    Lambda = D + G^T G + R R^T

where:
    D: block-diagonal positive floor (per-timestep)
    G^T G: banded temporal coupling (PSD by construction)
    R R^T: low-rank global correction

Two G modes are supported:
    - "diff" (Option A): first-difference form, (Gu)_t = W_t (u_t - u_{t-1})
    - "bidiag" (Option B): general block-bidiagonal, (Gu)_t = A_t u_t - B_t u_{t-1}

See docs/new_parameteraization.md Section 2 for mathematical details.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import namedtuple


StructuredFactors = namedtuple('StructuredFactors', ['diag_pos', 'W', 'B_mat', 'R'])
"""
Factors for the structured SPD precision head.

Fields:
    diag_pos: [B, H, d] — positive diagonal values (softplus + d_min)
    W: [B, H, mg, d] — G factor weights (W_t matrices)
    B_mat: [B, H-1, mg, d] or None — bidiag B_t matrices (None in diff mode)
    R: [B, n, rank] or None — low-rank factor
"""


class StructuredPBDiffPrecisionHead(nn.Module):
    """
    Neural network that predicts structured SPD precision matrix factors.

    Uses the decomposition Lambda = D + G^T G + R R^T to guarantee
    positive definiteness with better numerical stability than Cholesky.

    Args:
        D (int): Total trajectory dimension (H * d). Default: 96
        T (int): Number of timesteps. Default: 48
        wall_embed_dim (int): Dimension of wall encoding. Default: 64
        hidden_dim (int): Hidden layer width. Default: 256
        use_wall_cond (bool): Whether to use wall conditioning. Default: True
        cond_mode (str): Conditioning mode: 'concat' or 'film'. Default: 'concat'
        use_raw_wall_coords (bool): Use raw wall coordinates as input. Default: False
        num_walls (int): Number of walls for raw coords. Default: 21
        wall_coord_dim (int): Coordinate dimension per wall. Default: 3
        d_min (float): Positive floor for diagonal. Default: 1e-3
        rank (int): Rank of low-rank component R. 0 disables. Default: 4
        mg (int or None): Inner dimension of G factor. None defaults to d. Default: None
        g_mode (str): G parameterization: 'diff' or 'bidiag'. Default: 'diff'
    """

    def __init__(
        self,
        D=96,
        T=48,
        wall_embed_dim=64,
        hidden_dim=256,
        use_wall_cond=True,
        cond_mode='concat',
        use_raw_wall_coords=False,
        num_walls=21,
        wall_coord_dim=3,
        d_min=1e-3,
        rank=4,
        mg=None,
        g_mode='diff',
    ):
        super().__init__()

        # Dimensions
        self.D = D
        self.T = T
        self.d = D // T  # per-step state dimension (general, not hardcoded to 2)
        assert D == T * self.d, f"D={D} must equal T={T} * d={self.d}"
        self.n = D  # flattened trajectory dimension

        # Structured head settings
        self.d_min = d_min
        self.rank = rank
        self.mg = self.d if mg is None else mg
        assert g_mode in ('diff', 'bidiag'), f"g_mode must be 'diff' or 'bidiag', got {g_mode}"
        self.g_mode = g_mode

        # Wall conditioning settings
        self.wall_embed_dim = wall_embed_dim
        self.hidden_dim = hidden_dim
        self.use_wall_cond = use_wall_cond
        self.cond_mode = cond_mode
        self.use_raw_wall_coords = use_raw_wall_coords
        self.num_walls = num_walls
        self.wall_coord_dim = wall_coord_dim
        self.raw_wall_dim = num_walls * wall_coord_dim if use_raw_wall_coords else 0

        # Input dimension: traj + raw_wall_coords (if enabled) + wall_embed (if concat mode)
        if use_wall_cond and cond_mode == 'concat':
            input_dim = D + wall_embed_dim + self.raw_wall_dim
        else:
            input_dim = D + self.raw_wall_dim

        # Backbone MLP (same architecture as PBDiffPrecisionHead)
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

        # Output heads for structured factors
        # Diagonal: H * d parameters (one per dimension per timestep)
        self.out_diag = nn.Linear(hidden_dim, T * self.d)

        # G factor: W_t matrices [mg, d] for each timestep
        self.out_diff = nn.Linear(hidden_dim, T * self.mg * self.d)

        # Bidiag mode: additional B_t matrices for t=2..H (H-1 matrices)
        if g_mode == 'bidiag' and T > 1:
            self.out_diff_B = nn.Linear(hidden_dim, (T - 1) * self.mg * self.d)
        else:
            self.out_diff_B = None

        # Low-rank component: R matrix [n, rank]
        if rank > 0:
            self.out_lowrank = nn.Linear(hidden_dim, self.n * rank)
        else:
            self.out_lowrank = None

    def forward(self, traj, wall_embed=None, wall_locations=None, start_pos=None, end_pos=None):
        """
        Forward pass: predict structured precision factors.

        Args:
            traj: Trajectories [B, H, d] or flattened [B, D]
            wall_embed: Wall encoding [B, wall_embed_dim]
            wall_locations: Raw wall coordinates [B, num_walls * wall_coord_dim]
            start_pos: Start position [B, d] (unused, for interface compat)
            end_pos: End position [B, d] (unused, for interface compat)

        Returns:
            StructuredFactors namedtuple with (diag_pos, W, B_mat, R)
        """
        # Handle both [B, H, d] and [B, D] input formats
        if traj.dim() == 3:
            B = traj.shape[0]
            traj_flat = traj.reshape(B, -1)
        else:
            B = traj.shape[0]
            traj_flat = traj

        # Build input list
        inputs = [traj_flat]

        # Add raw wall coordinates if enabled
        if self.use_raw_wall_coords and wall_locations is not None:
            wall_raw = wall_locations.reshape(B, -1)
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

        # Compute factors
        # Diagonal: softplus + floor
        diag_raw = self.out_diag(h).view(B, self.T, self.d)
        diag_pos = F.softplus(diag_raw) + self.d_min  # [B, H, d]

        # G factor weights W
        W = self.out_diff(h).view(B, self.T, self.mg, self.d)  # [B, H, mg, d]

        # Bidiag B matrices (None in diff mode)
        B_mat = None
        if self.out_diff_B is not None:
            B_mat = self.out_diff_B(h).view(B, self.T - 1, self.mg, self.d)  # [B, H-1, mg, d]

        # Low-rank factor R
        R = None
        if self.out_lowrank is not None:
            R = self.out_lowrank(h).view(B, self.n, self.rank)  # [B, n, rank]

        return StructuredFactors(diag_pos=diag_pos, W=W, B_mat=B_mat, R=R)

    def apply_G(self, u, W, B_mat=None):
        """
        Apply the G factor: z = G u.

        For diff mode:
            (Gu)_1 = W_1 u_1
            (Gu)_t = W_t (u_t - u_{t-1}),  t >= 2

        For bidiag mode:
            (Gu)_1 = W_1 u_1
            (Gu)_t = W_t u_t - B_t u_{t-1},  t >= 2

        Args:
            u: [B, H, d]
            W: [B, H, mg, d]
            B_mat: [B, H-1, mg, d] or None

        Returns:
            z: [B, H, mg]
        """
        B, H, d = u.shape

        # First timestep: z_1 = W_1 u_1
        # einsum: (B, mg, d) x (B, d) -> (B, mg)
        z1 = torch.einsum('bmd,bd->bm', W[:, 0], u[:, 0])  # [B, mg]

        if H == 1:
            return z1.unsqueeze(1)  # [B, 1, mg]

        if self.g_mode == 'diff':
            # diff mode: z_t = W_t (u_t - u_{t-1})
            du = u[:, 1:] - u[:, :-1]  # [B, H-1, d]
            z_rest = torch.einsum('bhmd,bhd->bhm', W[:, 1:], du)  # [B, H-1, mg]
        else:
            # bidiag mode: z_t = W_t u_t - B_t u_{t-1}
            Wu = torch.einsum('bhmd,bhd->bhm', W[:, 1:], u[:, 1:])  # [B, H-1, mg]
            Bu = torch.einsum('bhmd,bhd->bhm', B_mat, u[:, :-1])  # [B, H-1, mg]
            z_rest = Wu - Bu  # [B, H-1, mg]

        z = torch.cat([z1.unsqueeze(1), z_rest], dim=1)  # [B, H, mg]
        return z

    def apply_Gt(self, z, W, B_mat=None):
        """
        Apply the adjoint G^T: out = G^T z.

        For diff mode:
            (G^T z)_1 = W_1^T z_1 - W_2^T z_2
            (G^T z)_t = W_t^T z_t - W_{t+1}^T z_{t+1},  2 <= t < H
            (G^T z)_H = W_H^T z_H

        For bidiag mode:
            (G^T z)_1 = W_1^T z_1 - B_1^T z_2
            (G^T z)_t = W_t^T z_t - B_t^T z_{t+1},  2 <= t < H
            (G^T z)_H = W_H^T z_H

        Args:
            z: [B, H, mg]
            W: [B, H, mg, d]
            B_mat: [B, H-1, mg, d] or None

        Returns:
            out: [B, H, d]
        """
        B, H, mg = z.shape
        device, dtype = z.device, z.dtype

        out = torch.zeros(B, H, self.d, device=device, dtype=dtype)

        # Contribution from W^T z (all timesteps)
        # For t=1: W_1^T z_1
        # For t>=2 in diff mode: W_t^T z_t (from the u_t term in Gu_t = W_t(u_t - u_{t-1}))
        # For t>=2 in bidiag mode: W_t^T z_t (from the W_t u_t term)
        out += torch.einsum('bhmd,bhm->bhd', W, z)  # [B, H, d]

        if H > 1:
            if self.g_mode == 'diff':
                # diff mode: the -u_{t-1} in W_t(u_t - u_{t-1}) contributes -W_t^T z_t to timestep t-1
                contrib = torch.einsum('bhmd,bhm->bhd', W[:, 1:], z[:, 1:])  # [B, H-1, d]
                out[:, :-1] -= contrib
            else:
                # bidiag mode: the -B_t u_{t-1} contributes -B_t^T z_t to timestep t-1
                contrib = torch.einsum('bhmd,bhm->bhd', B_mat, z[:, 1:])  # [B, H-1, d]
                out[:, :-1] -= contrib

        return out

    def matvec(self, factors, u):
        """
        Matrix-free matvec: Lambda u = D u + G^T(G u) + R(R^T u).

        Args:
            factors: StructuredFactors from forward()
            u: [B, H, d]

        Returns:
            result: [B, H, d]
        """
        diag_pos, W, B_mat, R = factors

        # D u: element-wise multiply
        result = diag_pos * u  # [B, H, d]

        # G^T G u
        z = self.apply_G(u, W, B_mat)  # [B, H, mg]
        result = result + self.apply_Gt(z, W, B_mat)  # [B, H, d]

        # R R^T u
        if R is not None:
            B_size = u.shape[0]
            u_flat = u.reshape(B_size, self.n)  # [B, n]
            Rt_u = torch.einsum('bnr,bn->br', R, u_flat)  # [B, rank]
            RRt_u = torch.einsum('bnr,br->bn', R, Rt_u)  # [B, n]
            result = result + RRt_u.view(B_size, self.T, self.d)

        return result

    def matvec_batch(self, factors, U):
        """
        Batched matvec for multiple probes.

        Args:
            factors: StructuredFactors from forward()
            U: [B, K, n] — K probe vectors per sample

        Returns:
            result: [B, K, n]
        """
        B, K, n = U.shape

        # Reshape probes: [B, K, n] -> [B*K, H, d]
        # Expand factors to match: each factor repeated K times
        u = U.reshape(B * K, self.T, self.d)

        # Expand factors: repeat each sample K times
        diag_pos = factors.diag_pos.unsqueeze(1).expand(B, K, self.T, self.d).reshape(B * K, self.T, self.d)
        W = factors.W.unsqueeze(1).expand(B, K, self.T, self.mg, self.d).reshape(B * K, self.T, self.mg, self.d)

        B_mat = None
        if factors.B_mat is not None:
            B_mat = factors.B_mat.unsqueeze(1).expand(B, K, self.T - 1, self.mg, self.d).reshape(B * K, self.T - 1, self.mg, self.d)

        R = None
        if factors.R is not None:
            R = factors.R.unsqueeze(1).expand(B, K, self.n, self.rank).reshape(B * K, self.n, self.rank)

        expanded_factors = StructuredFactors(diag_pos=diag_pos, W=W, B_mat=B_mat, R=R)

        # Apply matvec
        result = self.matvec(expanded_factors, u)  # [B*K, H, d]

        # Reshape back: [B*K, H, d] -> [B, K, n]
        return result.reshape(B, K, n)

    def form_dense_precision(self, factors):
        """
        Form the explicit dense precision matrix Lambda = D + G^T G + R R^T.

        For inference/covariance extraction only. Do not use during training.

        Args:
            factors: StructuredFactors from forward()

        Returns:
            Lambda: [B, n, n] dense precision matrix
        """
        diag_pos, W, B_mat, R = factors
        B = diag_pos.shape[0]
        device, dtype = diag_pos.device, diag_pos.dtype

        Lambda = torch.zeros(B, self.n, self.n, device=device, dtype=dtype)

        # D: block-diagonal
        # diag_pos: [B, H, d] -> flatten to [B, n], then set diagonal
        d_flat = diag_pos.reshape(B, self.n)
        idx = torch.arange(self.n, device=device)
        Lambda[:, idx, idx] = d_flat

        # G^T G: apply G to each basis vector via identity columns
        # More efficient: build G explicitly as [B, H*mg, n] then compute G^T G
        # But for inference, we can just use matvec on identity columns
        # Even better: build G directly
        G = self._build_G_dense(W, B_mat)  # [B, H*mg, n]
        Lambda = Lambda + torch.bmm(G.transpose(1, 2), G)  # [B, n, n]

        # R R^T
        if R is not None:
            Lambda = Lambda + torch.bmm(R, R.transpose(1, 2))  # [B, n, n]

        return Lambda

    def _build_G_dense(self, W, B_mat):
        """
        Build the dense G matrix for form_dense_precision.

        Args:
            W: [B, H, mg, d]
            B_mat: [B, H-1, mg, d] or None

        Returns:
            G: [B, H*mg, n]
        """
        B = W.shape[0]
        H, mg, d = self.T, self.mg, self.d
        device, dtype = W.device, W.dtype

        G = torch.zeros(B, H * mg, self.n, device=device, dtype=dtype)

        # First timestep: G[0:mg, 0:d] = W_1
        G[:, :mg, :d] = W[:, 0]  # [B, mg, d]

        if H > 1:
            if self.g_mode == 'diff':
                # diff mode: row block t has W_t in column block t and -W_t in column block t-1
                for t in range(1, H):
                    row_start = t * mg
                    col_curr = t * d
                    col_prev = (t - 1) * d
                    G[:, row_start:row_start + mg, col_curr:col_curr + d] = W[:, t]
                    G[:, row_start:row_start + mg, col_prev:col_prev + d] = -W[:, t]
            else:
                # bidiag mode: row block t has W_t in column block t and -B_t in column block t-1
                for t in range(1, H):
                    row_start = t * mg
                    col_curr = t * d
                    col_prev = (t - 1) * d
                    G[:, row_start:row_start + mg, col_curr:col_curr + d] = W[:, t]
                    G[:, row_start:row_start + mg, col_prev:col_prev + d] = -B_mat[:, t - 1]

        return G
