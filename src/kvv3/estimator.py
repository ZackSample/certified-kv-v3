"""V3 Exact Set R + Defensive Horvitz-Thompson / SNIS Tail Importance Sampling & Variance."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from kvv3.block_proxy import (
    BlockStats,
    V3Layout,
    build_block_stats,
    compute_layout,
    score_blocks_mgf,
    select_primary_blocks,
)
from kvv3.sketch import WhitenedSketch, fit_whitened_svd


@dataclass
class V3AttentionResult:
    y_hat: np.ndarray
    Z_hat_scaled: np.ndarray
    N_hat_scaled: np.ndarray
    shift: np.ndarray
    se_hat_sq: np.ndarray
    R_indices: np.ndarray
    T_indices: np.ndarray
    sampled_J: np.ndarray
    sampled_pi: np.ndarray
    primary_blocks: np.ndarray
    opened_blocks: np.ndarray
    extra_opened: int
    pi_full: np.ndarray | None
    layout: V3Layout


def exact_attention(K: np.ndarray, V: np.ndarray, X: np.ndarray) -> np.ndarray:
    K64 = np.asarray(K, dtype=np.float64)
    V64 = np.asarray(V, dtype=np.float64)
    X64 = np.asarray(X, dtype=np.float64)
    single = X64.ndim == 1
    if single:
        X64 = X64[None, :]
    logits = X64 @ K64.T
    m = np.max(logits, axis=1, keepdims=True)
    w = np.exp(logits - m)
    Z = np.sum(w, axis=1, keepdims=True)
    y = (w @ V64) / Z
    return y[0] if single else y


def _logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(res, axis=axis)


def v3_attention_gqa(
    K: np.ndarray,
    V: np.ndarray,
    X: np.ndarray,
    sketch: WhitenedSketch | None = None,
    stats: BlockStats | None = None,
    layout: V3Layout | None = None,
    f: float = 0.25,
    Q_sample: np.ndarray | None = None,
    seed: int = 0,
    allow_dynamic_open: bool = True,
    return_pi_full: bool = False,
    allow_small_n: bool = False,
) -> V3AttentionResult:
    """Run full V3 sublinear attention for a GQA head group G sharing one KV head."""
    K64 = np.asarray(K, dtype=np.float64)
    V64 = np.asarray(V, dtype=np.float64)
    X64 = np.asarray(X, dtype=np.float64)
    if X64.ndim == 1:
        X64 = X64[None, :]

    n, d = K64.shape
    G = X64.shape[0]

    if layout is None:
        layout = compute_layout(n=n, d=d, f=f, allow_small_n=allow_small_n)

    A, M, L = layout.A, layout.M, layout.L
    K_A = K64[:A]

    if sketch is None:
        sketch = fit_whitened_svd(K_A, Q_sample=Q_sample, r=layout.r)
    if stats is None:
        stats = build_block_stats(sketch.K8, M=M, L=L)

    zeta, phi = score_blocks_mgf(sketch.mu_K, stats, X64, sketch.Phi)
    primary_blocks, _ = select_primary_blocks(phi, layout.m_p)
    primary_set = set(int(b) for b in primary_blocks)

    mean_term = X64 @ sketch.mu_K
    P_token_indices = np.concatenate(
        [np.arange(b * L, (b + 1) * L, dtype=np.int64) for b in primary_blocks]
    )
    K8_P = sketch.K8[P_token_indices].astype(np.float64)
    s_P = zeta @ K8_P.T + mean_term[:, None]

    m_P = np.max(s_P, axis=1, keepdims=True)
    p_P = np.exp(s_P - m_P)
    p_P /= np.sum(p_P, axis=1, keepdims=True)
    tok_priority = np.max(p_P, axis=0)

    n_exact_cold = layout.N_rows - layout.S
    if n_exact_cold <= 0 or layout.S < 1:
        raise ValueError(f"Invalid budget: N_rows={layout.N_rows}, S={layout.S}")
    top_local = np.argsort(-tok_priority, kind="mergesort")[:n_exact_cold]
    R_cold = np.sort(P_token_indices[top_local])
    H_indices = np.arange(A, n, dtype=np.int64)
    R_indices = np.concatenate([R_cold, H_indices])

    in_R = np.zeros(A, dtype=bool)
    in_R[R_cold] = True
    T_indices = np.flatnonzero(~in_R)
    T_size = int(T_indices.size)
    if T_size == 0:
        raise ValueError("Tail T is empty; N_rows - S must be < A")

    block_tail_mask = (~in_R).reshape(M, L)
    block_tail_counts = block_tail_mask.sum(axis=1)
    p_pos = {int(b): idx for idx, b in enumerate(primary_blocks)}

    log_W = np.full((G, M), -np.inf, dtype=np.float64)
    opened_cond_p: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for b in range(M):
        cnt = int(block_tail_counts[b])
        if cnt == 0:
            continue
        if b in p_pos:
            idx = p_pos[b]
            s_b = s_P[:, idx * L : (idx + 1) * L]
            local_t = np.flatnonzero(block_tail_mask[b])
            s_bt = s_b[:, local_t]
            lse = _logsumexp(s_bt, axis=1)
            log_W[:, b] = lse
            p_hib = np.exp(s_bt - lse[:, None])
            opened_cond_p[b] = (b * L + local_t, p_hib)
        else:
            log_W[:, b] = phi[:, b]

    lse_all = _logsumexp(log_W, axis=1)
    omega = np.exp(log_W - lse_all[:, None])
    omega = np.where(np.isfinite(omega), omega, 0.0)
    omega_bar = omega.mean(axis=0)

    pi_cat = 0.9 * omega_bar + 0.1 * (block_tail_counts.astype(np.float64) / T_size)
    pi_cat /= pi_cat.sum()

    rng = np.random.default_rng(seed)
    S = layout.S
    sampled_J = np.empty(S, dtype=np.int64)
    sampled_pi = np.empty(S, dtype=np.float64)

    opened_set = set(primary_set)
    extra_opened = 0

    def open_block(b: int) -> None:
        nonlocal extra_opened
        tok_ids = np.arange(b * L, (b + 1) * L, dtype=np.int64)
        K8_b = sketch.K8[tok_ids].astype(np.float64)
        s_b = zeta @ K8_b.T + mean_term[:, None]
        lse = _logsumexp(s_b, axis=1)
        p_hib = np.exp(s_b - lse[:, None])
        opened_cond_p[b] = (tok_ids, p_hib)
        opened_set.add(b)
        extra_opened += 1

    cdf_blocks = np.cumsum(pi_cat)
    cdf_blocks[-1] = 1.0

    for j in range(S):
        u_b = rng.random()
        b = int(np.searchsorted(cdf_blocks, u_b, side="right"))
        if b >= M:
            b = M - 1
        while block_tail_counts[b] == 0:
            b = (b + 1) % M

        if (b not in opened_set) and allow_dynamic_open and (extra_opened < layout.nu_star):
            open_block(b)

        if b in opened_set:
            tok_ids, p_hib = opened_cond_p[b]
            avg_omega_p = (omega[:, b : b + 1] * p_hib).mean(axis=0)
            pi_tok = 0.9 * avg_omega_p + (0.1 / T_size)
            cond_prob = pi_tok / pi_tok.sum()
            u_i = rng.random()
            cdf_i = np.cumsum(cond_prob)
            cdf_i[-1] = 1.0
            local_pick = int(np.searchsorted(cdf_i, u_i, side="right"))
            if local_pick >= tok_ids.size:
                local_pick = tok_ids.size - 1
            sampled_J[j] = tok_ids[local_pick]
            sampled_pi[j] = pi_tok[local_pick]
        else:
            local_pick = int(rng.integers(0, L))
            sampled_J[j] = b * L + local_pick
            sampled_pi[j] = pi_cat[b] / L

    logits_R = X64 @ K64[R_indices].T
    logits_S = X64 @ K64[sampled_J].T

    shift = np.maximum(np.max(logits_R, axis=1), np.max(logits_S, axis=1))
    w_R = np.exp(logits_R - shift[:, None])
    Z_R = np.sum(w_R, axis=1)
    N_R = w_R @ V64[R_indices]

    w_S = np.exp(logits_S - shift[:, None])
    ht_weights = w_S / (S * sampled_pi[None, :])
    Z_T_hat = np.sum(ht_weights, axis=1)
    N_T_hat = ht_weights @ V64[sampled_J]

    Z_hat = Z_R + Z_T_hat
    N_hat = N_R + N_T_hat
    y_hat = N_hat / Z_hat[:, None]

    V_S = V64[sampled_J]
    se_hat_sq = np.zeros(G, dtype=np.float64)
    if S > 1:
        for h in range(G):
            coeff = ht_weights[h] / Z_hat[h]
            diff = V_S - y_hat[h][None, :]
            psi = coeff[:, None] * diff
            sum_sq_norm = float(np.sum(psi * psi))
            sum_vec = np.sum(psi, axis=0)
            norm_sum_sq = float(np.dot(sum_vec, sum_vec))
            se_hat_sq[h] = max(0.0, (S * sum_sq_norm - norm_sum_sq) / (S - 1))

    pi_full = None
    if return_pi_full:
        pi_full = np.zeros(A, dtype=np.float64)
        for b in range(M):
            if block_tail_counts[b] == 0:
                continue
            if b in opened_set:
                tok_ids, p_hib = opened_cond_p[b]
                avg_omega_p = (omega[:, b : b + 1] * p_hib).mean(axis=0)
                pi_full[tok_ids] = 0.9 * avg_omega_p + (0.1 / T_size)
            else:
                pi_full[b * L : (b + 1) * L] = pi_cat[b] / L

    return V3AttentionResult(
        y_hat=y_hat,
        Z_hat_scaled=Z_hat,
        N_hat_scaled=N_hat,
        shift=shift,
        se_hat_sq=se_hat_sq,
        R_indices=R_indices,
        T_indices=T_indices,
        sampled_J=sampled_J,
        sampled_pi=sampled_pi,
        primary_blocks=primary_blocks,
        opened_blocks=np.array(sorted(opened_set), dtype=np.int64),
        extra_opened=extra_opened,
        pi_full=pi_full,
        layout=layout,
    )


def exact_variance_metrics(
    K: np.ndarray,
    V: np.ndarray,
    x: np.ndarray,
    R_indices: np.ndarray,
    T_indices: np.ndarray,
    pi_T: np.ndarray,
    S: int,
) -> dict[str, float]:
    K64 = np.asarray(K, dtype=np.float64)
    V64 = np.asarray(V, dtype=np.float64)
    x64 = np.asarray(x, dtype=np.float64)

    logits = K64 @ x64
    m = float(np.max(logits))
    w = np.exp(logits - m)
    Z = float(np.sum(w))
    y = (w @ V64) / Z

    w_T = w[T_indices]
    Z_T = float(np.sum(w_T))
    tau = Z_T / Z
    p_T = w_T / Z_T
    g_T = p_T / pi_T

    exp_D2 = float(np.sum((p_T ** 2) / pi_T))
    D_2 = float(np.log(max(exp_D2, 1.0)))
    E_Delta_sq = (tau ** 2 / S) * (exp_D2 - 1.0)

    U = g_T[:, None] * (V64[T_indices] - y[None, :])
    mean_U = pi_T @ U
    diff_U = U - mean_U[None, :]
    tr_cov = float(np.sum(pi_T[:, None] * (diff_U ** 2)))
    E_weighted_l2_sq = (tau ** 2 / S) * tr_cov

    return {
        "tau": tau,
        "D_2": D_2,
        "exp_D2": exp_D2,
        "E_Delta_sq": E_Delta_sq,
        "tr_cov": tr_cov,
        "E_weighted_l2_sq": E_weighted_l2_sq,
    }
