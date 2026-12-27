"""Query-whitened low-rank SVD (r = d/8) and INT8 key sketch.

Equations:
    K_c = K - 1 * mu_K^T
    P P^T = Sigma_Q
    r = d / 8
    E_r = SVD_r(K_c P)
    K_8_tilde = int8(K_c P E_r D_c^{-1})
    Phi = P^{-T} E_r D_c
    s_tilde_h = K_8_tilde Phi^T x_h + 1 * mu_K^T x_h
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class WhitenedSketch:
    """Query-whitened rank-r INT8 key sketch for archived keys K in R^{A x d}."""

    mu_K: np.ndarray        # (d,) float64
    P: np.ndarray           # (d, d) float64, P @ P.T == Sigma_Q
    P_inv: np.ndarray       # (d, d) float64, P^{-1}
    E_r: np.ndarray         # (d, r) float64, orthonormal columns (right singular vectors of K_c P)
    d_c: np.ndarray         # (r,) float64, diagonal of D_c (per-component INT8 scale)
    Phi: np.ndarray         # (d, r) float64, P^{-T} E_r D_c
    K8: np.ndarray          # (A, r) int8, quantized projected keys
    singular_values: np.ndarray  # (r,) float64, top-r singular values of K_c P

    @property
    def A(self) -> int:
        return int(self.K8.shape[0])

    @property
    def d(self) -> int:
        return int(self.mu_K.shape[0])

    @property
    def r(self) -> int:
        return int(self.K8.shape[1])


def estimate_query_whitener(
    Q_sample: np.ndarray | None = None,
    Sigma_Q: np.ndarray | None = None,
    d: int | None = None,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute SPD Sigma_Q and factor P with P @ P.T = Sigma_Q, plus P_inv."""
    if Sigma_Q is not None:
        S = np.asarray(Sigma_Q, dtype=np.float64)
        S = 0.5 * (S + S.T)
        dim = S.shape[0]
        if eps > 0.0:
            S = S + eps * np.eye(dim, dtype=np.float64)
    elif Q_sample is not None:
        Q = np.asarray(Q_sample, dtype=np.float64)
        if Q.ndim != 2:
            raise ValueError(f"Q_sample must be 2D (M_q, d), got {Q.shape}")
        dim = Q.shape[1]
        S = (Q.T @ Q) / max(Q.shape[0], 1) + eps * np.eye(dim, dtype=np.float64)
    else:
        if d is None:
            raise ValueError("Provide Q_sample, Sigma_Q, or d")
        S = np.eye(d, dtype=np.float64)

    P = np.linalg.cholesky(S)
    P_inv = np.linalg.solve(P, np.eye(P.shape[0], dtype=np.float64))
    return S, P, P_inv


def fit_whitened_svd(
    K: np.ndarray,
    Q_sample: np.ndarray | None = None,
    Sigma_Q: np.ndarray | None = None,
    r: int | None = None,
    eps: float = 1e-5,
    method: str = "gram",
) -> WhitenedSketch:
    """Build V3 query-whitened rank-r INT8 key sketch.

    method='gram' (default, O(A d^2 + d^3)): computes C_K = K_c^T K_c,
      forms M_d = P^T C_K P (only d x d), and takes top-r eigenvectors E_r.
    method='svd': direct np.linalg.svd(K_c @ P, full_matrices=False) for reference checks.
    """
    K64 = np.asarray(K, dtype=np.float64)
    if K64.ndim != 2:
        raise ValueError(f"K must be 2D (A, d), got {K64.shape}")
    A, d = K64.shape
    if r is None:
        r = max(1, d // 8)
    if not (1 <= r <= d):
        raise ValueError(f"r must be in [1, d={d}], got {r}")

    mu_K = K64.mean(axis=0)
    K_c = K64 - mu_K[None, :]

    _, P, P_inv = estimate_query_whitener(Q_sample=Q_sample, Sigma_Q=Sigma_Q, d=d, eps=eps)

    if method == "gram":
        C_K = K_c.T @ K_c
        M_d = P.T @ C_K @ P
        M_d = 0.5 * (M_d + M_d.T)
        eigvals, eigvecs = np.linalg.eigh(M_d)
        order = np.argsort(eigvals)[::-1][:r]
        E_r = eigvecs[:, order]
        svals = np.sqrt(np.maximum(eigvals[order], 0.0))
    elif method == "svd":
        _, svals_all, Vt = np.linalg.svd(K_c @ P, full_matrices=False)
        E_r = Vt[:r, :].T
        svals = svals_all[:r]
    else:
        raise ValueError(f"Unknown method: {method}")

    for j in range(r):
        idx = int(np.argmax(np.abs(E_r[:, j])))
        if E_r[idx, j] < 0.0:
            E_r[:, j] = -E_r[:, j]

    PE_r = P @ E_r
    Z = K_c @ PE_r

    d_c = np.max(np.abs(Z), axis=0) / 127.0
    d_c = np.where(d_c > 1e-12, d_c, 1.0)

    K8 = np.clip(np.rint(Z / d_c[None, :]), -127, 127).astype(np.int8)
    Phi = (P_inv.T @ E_r) * d_c[None, :]

    return WhitenedSketch(
        mu_K=mu_K,
        P=P,
        P_inv=P_inv,
        E_r=E_r,
        d_c=d_c,
        Phi=Phi,
        K8=K8,
        singular_values=svals,
    )


def score_sketch(sketch: WhitenedSketch, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute projected queries zeta_h = Phi^T x_h and sketch scores s_tilde_h."""
    X64 = np.asarray(X, dtype=np.float64)
    single = X64.ndim == 1
    if single:
        X64 = X64[None, :]

    zeta = X64 @ sketch.Phi
    mean_term = X64 @ sketch.mu_K
    s_tilde = zeta @ sketch.K8.astype(np.float64).T + mean_term[:, None]

    if single:
        return zeta[0], s_tilde[0]
    return zeta, s_tilde
