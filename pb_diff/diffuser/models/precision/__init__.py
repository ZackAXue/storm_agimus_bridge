"""
Precision Head Module for pb_diff Trajectory Planning

This module implements uncertainty quantification for pb_diff's diffusion-based
motion planning via precision matrices (inverse covariances).

Key components:
    - PBDiffPrecisionHead: Neural network predicting block-tridiagonal precision matrices
    - HVP utilities: Hessian-Vector Product computation from DDPM score function
    - Precision utilities: Covariance extraction and uncertainty ellipse generation
"""

from .precision_head import (
    PBDiffPrecisionHead,
    TrajEncoder,
    temporal_smoothness_penalty,
    temporal_smoothness_penalty_batch,
    diagonal_variation_penalty_batch,
    trace_variation_penalty_batch,
)
from .hvp import (
    hvp_from_pbdiff,
    hvp_batch_from_pbdiff,
    sample_markov_aware_probes,
    compute_precision_hvp_loss,
    compute_pbdiff_precision_hvp_loss,  # Alias for backward compatibility
    sigma_to_timestep,
    compute_Au_batch,
    compute_trace_loss,
    # DCT global probes
    dct_mode,
    build_dct_probe,
    get_global_dct_probes,
    # Full Hessian training
    compute_full_hessian_batched,
    compute_abs_eigenvalue_hessian,
    compute_precision_full_hessian_loss,
)
from .structured_head import (
    StructuredPBDiffPrecisionHead,
    StructuredFactors,
)
from .precision_utils import (
    block_marginal_from_factors,
    full_cov_from_factors,
    invert_spd_matrix,
    mahalanobis_sq,
    chi2_ppf_df2,
    extract_diagonal_blocks,
    compute_uncertainty_ellipse,
)

__all__ = [
    # Precision Head
    'PBDiffPrecisionHead',
    'TrajEncoder',
    'temporal_smoothness_penalty',
    'temporal_smoothness_penalty_batch',
    'diagonal_variation_penalty_batch',
    'trace_variation_penalty_batch',
    # HVP
    'hvp_from_pbdiff',
    'hvp_batch_from_pbdiff',
    'sample_markov_aware_probes',
    'compute_precision_hvp_loss',
    'compute_pbdiff_precision_hvp_loss',
    'sigma_to_timestep',
    'compute_Au_batch',
    'compute_trace_loss',
    # DCT global probes
    'dct_mode',
    'build_dct_probe',
    'get_global_dct_probes',
    # Full Hessian training
    'compute_full_hessian_batched',
    'compute_abs_eigenvalue_hessian',
    'compute_precision_full_hessian_loss',
    # Structured Precision Head
    'StructuredPBDiffPrecisionHead',
    'StructuredFactors',
    # Utilities
    'block_marginal_from_factors',
    'full_cov_from_factors',
    'invert_spd_matrix',
    'mahalanobis_sq',
    'chi2_ppf_df2',
    'extract_diagonal_blocks',
    'compute_uncertainty_ellipse',
]
