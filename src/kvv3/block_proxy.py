"""2-level sqrt(n) partition, O(sqrt(n)) byte cap B_cap, and Gaussian MGF block proxy."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class V3Layout:
    n: int
    d: int
    r: int
    f: float
    M: int
    L: int
    A: int
    H_len: int
    m_p: int
    nu_star: int
    C_nu_star: int
    B_cap: int
    N_rows: int
    S: int

    def C(self, nu: int) -> int:
        if not (0 <= nu <= self.nu_star):
            raise ValueError(f"nu={nu} must be in [0, nu_*={self.nu_star}]")
        block_meta = (2 * self.M * self.r) if (self.m_p < self.M) else 0
        return block_meta + (self.m_p + nu) * self.L * self.r + 2 * self.d * self.r + 4 * self.d


@dataclass(frozen=True)
class BlockStats:
    M: int
    L: int
    a_b: np.ndarray      # (M, r)
    sigma_b: np.ndarray  # (M, r)


def compute_layout(
    n: int,
    d: int,
    f: float = 0.25,
    r: int | None = None,
    min_hot: int = 512,
    allow_small_n: bool = False,
) -> V3Layout:
    """Compute exact V3 2-level sqrt(n) partition & byte-cap layout."""
    if r is None:
        r = max(1, d // 8)
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")

    M = 1 << (int(math.floor(math.log2(n))) // 2)
    hot_floor = max(min_hot, M)
    if n <= hot_floor:
        if not allow_small_n:
            raise ValueError(f"n={n} too small for hot_floor={hot_floor}")
        hot_floor = max(1, min(min_hot, n // 4))
        M = max(1, min(M, n - hot_floor))

    L = (n - hot_floor) // M
    if L < 1:
        raise ValueError(f"Computed L={L} < 1 for n={n}, M={M}, hot_floor={hot_floor}")
    A = M * L
    H_len = n - A
    m_p = min(256, M)
    nu_star = min(128, M - m_p)

    block_meta = (2 * M * r) if (m_p < M) else 0
    C_nu_star = block_meta + (m_p + nu_star) * L * r + 2 * d * r + 4 * d
    B_cap = int(math.floor(4 * d * A * f * min(1.0, math.sqrt(32768.0 / n))))
    raw_rows = (B_cap - C_nu_star) // (4 * d + 4)
    N_rows = min(m_p * L - 1, raw_rows)
    if allow_small_n and N_rows < 4:
        N_rows = min(m_p * L - 1, max(4, A // 4))
    S = N_rows // 4

    return V3Layout(
        n=n, d=d, r=r, f=f,
        M=M, L=L, A=A, H_len=H_len,
        m_p=m_p, nu_star=nu_star,
        C_nu_star=C_nu_star, B_cap=B_cap,
        N_rows=N_rows, S=S,
    )


def build_block_stats(K8: np.ndarray, M: int, L: int) -> BlockStats:
    """Compute per-block mean a_b and std sigma_b over INT8 sketch K8 in R^{(M*L) x r}."""
    A, r = K8.shape
    if A != M * L:
        raise ValueError(f"Expected A={M * L} rows in K8, got {A}")
    blocks = K8.astype(np.float64).reshape(M, L, r)
    a_b = blocks.mean(axis=1)
    sigma_b = blocks.std(axis=1, ddof=0)
    return BlockStats(M=M, L=L, a_b=a_b, sigma_b=sigma_b)


def score_blocks_mgf(
    mu_K: np.ndarray,
    stats: BlockStats,
    X: np.ndarray,
    Phi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Gaussian MGF block proxy scores phi_{hb}."""
    X64 = np.asarray(X, dtype=np.float64)
    if X64.ndim == 1:
        X64 = X64[None, :]
    zeta = X64 @ Phi
    mean_term = X64 @ mu_K
    lin_term = zeta @ stats.a_b.T
    var_term = 0.5 * ((zeta ** 2) @ (stats.sigma_b ** 2).T)
    phi = math.log(stats.L) + mean_term[:, None] + lin_term + var_term
    return zeta, phi


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def select_primary_blocks(phi: np.ndarray, m_p: int) -> tuple[np.ndarray, np.ndarray]:
    """Select top m_p blocks by max_h softmax(phi_h)_b."""
    probs = _softmax_rows(phi)
    priority = np.max(probs, axis=0)
    M = phi.shape[1]
    if m_p >= M:
        return np.arange(M, dtype=np.int64), priority
    order = np.argsort(-priority, kind="mergesort")[:m_p]
    return np.sort(order.astype(np.int64)), priority
