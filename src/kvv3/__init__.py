"""V3 Certified Sublinear KV Attention ('Breaking Out of the Box').

Reference implementation of Stephane Fourdrinier's (@SFourdrinier) V3 formulation:
  - Query-whitened low-rank SVD (r = d/8) & INT8 key sketches
  - 2-level sqrt(n) Gaussian MGF block proxy & O(sqrt(n)) byte cap
  - Defensive Horvitz-Thompson / SNIS tail importance sampling & empirical variance
  - Deterministic Taylor (B_0) & INT8 (B_8) output error certificates
  - Online conformal / Robbins-Monro miss-rate auditor
"""

from kvv3.sketch import (
    WhitenedSketch,
    estimate_query_whitener,
    fit_whitened_svd,
    score_sketch,
)
from kvv3.block_proxy import (
    BlockStats,
    V3Layout,
    build_block_stats,
    compute_layout,
    score_blocks_mgf,
    select_primary_blocks,
)
from kvv3.estimator import (
    V3AttentionResult,
    exact_attention,
    exact_variance_metrics,
    v3_attention_gqa,
)
from kvv3.certificates import (
    B0Certificate,
    B8Certificate,
    TaylorRecord,
    beta_fn,
    build_taylor_record,
    byte_accounting,
    certify_b0,
    certify_b8,
    content_hash,
    multihead_output_bound,
)
from kvv3.auditor import ConformalAuditor

__all__ = [
    "WhitenedSketch",
    "estimate_query_whitener",
    "fit_whitened_svd",
    "score_sketch",
    "BlockStats",
    "V3Layout",
    "build_block_stats",
    "compute_layout",
    "score_blocks_mgf",
    "select_primary_blocks",
    "V3AttentionResult",
    "exact_attention",
    "exact_variance_metrics",
    "v3_attention_gqa",
    "B0Certificate",
    "B8Certificate",
    "TaylorRecord",
    "beta_fn",
    "build_taylor_record",
    "byte_accounting",
    "certify_b0",
    "certify_b8",
    "content_hash",
    "multihead_output_bound",
    "ConformalAuditor",
]
