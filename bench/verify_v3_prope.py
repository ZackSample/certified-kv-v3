"""
Verify V3 ("Breaking Out of the Box") mathematics for Qwen3.8-27B geometry:
  D=256, pRoPE=0.25 (32 split-half rotary pairs on dims 0..63, 192 NoPE dims on 64..255),
  G=6 GQA heads per KV head, S_sink=64 pinned sinks, r=d/8=32 INT8 key sketch,
  2-level sqrt(n) Gaussian MGF block proxy, Horvitz-Thompson SNIS tail sampling,
  empirical se^2, B_8 certificate, and Robbins-Monro conformal auditor.
"""
import math
import numpy as np


def apply_qwen38_prope(X: np.ndarray, positions: np.ndarray, theta: float = 1e7) -> np.ndarray:
    out = X.copy()
    freqs = theta ** (-np.arange(32, dtype=np.float64) / 32.0)
    angles = positions[:, None].astype(np.float64) * freqs[None, :]
    cs, sn = np.cos(angles), np.sin(angles)
    a, b = X[:, :32].astype(np.float64), X[:, 32:64].astype(np.float64)
    out[:, :32] = (a * cs - b * sn).astype(X.dtype)
    out[:, 32:64] = (b * cs + a * sn).astype(X.dtype)
    return out


def build_v3_index(K_arch: np.ndarray, Sigma_Q: np.ndarray, r: int = 32, M: int = 128,
                   prope_mode: int = 0, m_drop: int = 8, ridge_rel: float = 1e-3):
    A, d = K_arch.shape
    L = A // M
    K = K_arch[: M * L].astype(np.float64)
    mu_K = K.mean(axis=0)
    K_c = K - mu_K[None, :]

    Sq = 0.5 * (Sigma_Q + Sigma_Q.T).astype(np.float64)
    if prope_mode == 1:
        mask = np.ones(d, dtype=np.float64)
        for m in range(m_drop):
            mask[m] = 0.0
            mask[m + 32] = 0.0
        Sq = Sq * np.outer(mask, mask)
    elif prope_mode == 2:
        mask = np.zeros(d, dtype=np.float64)
        mask[64:] = 1.0
        for m in range(12, 32):
            mask[m] = 1.0
            mask[m + 32] = 1.0
        Sq = Sq * np.outer(mask, mask)

    tr = np.trace(Sq)
    lam = ridge_rel * max(tr / d, 1e-6)
    evals_q, evecs_q = np.linalg.eigh(Sq + lam * np.eye(d))
    evals_q = np.maximum(evals_q, 1e-12)
    P = (evecs_q * np.sqrt(evals_q)[None, :]) @ evecs_q.T
    P_inv = (evecs_q * (1.0 / np.sqrt(evals_q))[None, :]) @ evecs_q.T

    G_K = (K_c.T @ K_c) / float(M * L)
    M_W = 0.5 * (P @ G_K @ P + (P @ G_K @ P).T)
    svals, U = np.linalg.eigh(M_W)
    order = np.argsort(svals)[::-1]
    E_r = U[:, order[:r]]

    W_proj = P @ E_r
    Z = K_c @ W_proj
    max_abs = np.maximum(np.max(np.abs(Z), axis=0), 1e-6)
    D_c = max_abs / 127.0
    K8 = np.clip(np.round(Z / D_c[None, :]), -127, 127).astype(np.int8)
    Phi = (P_inv @ E_r) * D_c[None, :]

    K8_blocks = K8.reshape(M, L, r).astype(np.float64)
    a_b = K8_blocks.mean(axis=1)
    sigma_b = K8_blocks.std(axis=1)

    return {"mu_K": mu_K, "Phi": Phi, "K8": K8, "a_b": a_b, "sigma_b": sigma_b,
            "M": M, "L": L, "A": M * L, "svals": svals[order]}


def v3_attend_and_certify(idx, K_all, V_all, Q_group, sink=64, m_p=128, N_rows=512, rng_seed=42):
    G, d = Q_group.shape
    M, L, A = idx["M"], idx["L"], idx["A"]
    mu_K, Phi, K8, a_b, sigma_b = idx["mu_K"], idx["Phi"], idx["K8"], idx["a_b"], idx["sigma_b"]
    n = K_all.shape[0]
    arch_start, arch_end = sink, sink + A

    zeta = Q_group @ Phi
    mu_dot = Q_group @ mu_K
    phi = (math.log(L) + mu_dot[:, None] + zeta @ a_b.T
           + 0.5 * ((zeta[:, None, :] * sigma_b[None, :, :]) ** 2).sum(axis=2))
    phi_shift = phi - phi.max(axis=1, keepdims=True)
    omega = np.exp(phi_shift)
    omega /= omega.sum(axis=1, keepdims=True)

    m_p_eff = min(m_p, M)
    cand_blocks = np.argsort(omega.max(axis=0))[::-1][:m_p_eff]
    cand_toks = np.concatenate([np.arange(b * L, (b + 1) * L) for b in cand_blocks])
    s_tilde = zeta @ K8[cand_toks].astype(np.float64).T + mu_dot[:, None]
    st_shift = s_tilde - s_tilde.max(axis=1, keepdims=True)
    p_tilde = np.exp(st_shift)
    p_tilde /= p_tilde.sum(axis=1, keepdims=True)
    tok_score = p_tilde.max(axis=0)

    S = N_rows // 4
    R_cold_n = N_rows - S
    top_local = np.argpartition(tok_score, -R_cold_n)[-R_cold_n:]
    R_cold = np.sort(cand_toks[top_local])

    in_R = np.zeros(A, dtype=bool)
    in_R[R_cold] = True
    omega_bar = omega.mean(axis=0)
    pi_b_cat = 0.9 * omega_bar + 0.1 * (L / float(A))
    c_b = np.array([L - int(in_R[b * L : (b + 1) * L].sum()) for b in range(M)], dtype=np.float64)
    q_b = pi_b_cat * (c_b / float(L))
    q_b /= q_b.sum()

    rng = np.random.default_rng(rng_seed)
    sampled_blocks = rng.choice(M, size=S, replace=True, p=q_b)
    J = np.empty(S, dtype=np.int64)
    pi_J = np.empty(S, dtype=np.float64)
    for j in range(S):
        b = sampled_blocks[j]
        while True:
            off = int(rng.integers(0, L))
            idx_a = b * L + off
            if not in_R[idx_a]:
                J[j] = idx_a
                pi_J[j] = q_b[b] / c_b[b]
                break

    H_idx = np.concatenate([np.arange(0, sink), np.arange(arch_end, n)])
    R_full = np.concatenate([H_idx, arch_start + R_cold])
    J_full = arch_start + J

    logits_gt = Q_group @ K_all.T
    w_gt = np.exp(logits_gt - logits_gt.max(axis=1, keepdims=True))
    y_gt = (w_gt @ V_all) / w_gt.sum(axis=1, keepdims=True)

    logits_R = Q_group @ K_all[R_full].T
    logits_J = Q_group @ K_all[J_full].T
    m_shift = np.maximum(logits_R.max(axis=1, keepdims=True), logits_J.max(axis=1, keepdims=True))
    w_R = np.exp(logits_R - m_shift)
    w_J = np.exp(logits_J - m_shift)
    ht_mult = 1.0 / (S * pi_J[None, :])
    Z_hat = w_R.sum(axis=1) + (w_J * ht_mult).sum(axis=1)
    N_hat = w_R @ V_all[R_full] + (w_J * ht_mult) @ V_all[J_full]
    y_hat = N_hat / Z_hat[:, None]

    # Exact HT unbiasedness check for (Z_hat, N_hat) at same shift m_gt:
    m_gt = logits_gt.max(axis=1, keepdims=True)
    Z_true = np.exp(logits_gt - m_gt).sum(axis=1)
    Z_hat_gtshift = np.exp(logits_R - m_gt).sum(axis=1) + (np.exp(logits_J - m_gt) * ht_mult).sum(axis=1)

    se = np.zeros(G)
    for g in range(G):
        diff = V_all[J_full] - y_hat[g][None, :]
        coef = (w_J[g] * ht_mult[0]) / Z_hat[g]
        psi = coef[:, None] * diff
        se2 = max(0.0, (S * np.sum(psi ** 2) - np.sum(psi.sum(axis=0) ** 2)) / max(S - 1, 1))
        se[g] = math.sqrt(se2)

    s_all_arch = zeta @ K8.T + mu_dot[:, None]
    s_true_arch = Q_group @ K_all[arch_start:arch_end].T
    e8_max = np.max(np.abs(s_all_arch - s_true_arch), axis=1)
    T_idx_arch = np.where(~in_R)[0]
    c_v = V_all[arch_start + T_idx_arch].mean(axis=0)
    d_i_plus = np.linalg.norm(V_all[arch_start + T_idx_arch] - c_v[None, :], axis=1)
    B8_vals = np.zeros(G)
    rel_err = np.linalg.norm(y_hat - y_gt, axis=1) / np.linalg.norm(y_gt, axis=1)
    for g in range(G):
        s_shift = m_shift[g, 0]
        exp_t = np.exp(s_all_arch[g, T_idx_arch] - s_shift)
        L8 = np.sum(exp_t) * math.exp(-e8_max[g])
        U8 = np.sum(exp_t) * math.exp(e8_max[g])
        m8, h8 = 0.5 * (U8 + L8), 0.5 * (U8 - L8)
        V8_plus = math.exp(e8_max[g]) * np.sum(exp_t * d_i_plus)
        D8 = w_R[g].sum() + m8
        N8 = w_R[g] @ V_all[R_full] + m8 * c_v
        z = y_hat[g]
        num = np.linalg.norm(N8 - D8 * z) + V8_plus + h8 * np.linalg.norm(c_v - z)
        den = np.linalg.norm(N8) - V8_plus - h8 * np.linalg.norm(c_v)
        B8_vals[g] = num / den if den > 0 else float("inf")

    return {"rel_err": rel_err, "se": se, "e8_max": e8_max, "B8": B8_vals,
            "R_cold": R_cold, "y_hat": y_hat, "y_gt": y_gt,
            "Z_true": Z_true, "Z_hat_gtshift": Z_hat_gtshift}


def main():
    rng = np.random.default_rng(12345)
    n, d, G, sink = 16384, 256, 6, 64
    M = 128  # Exact V3 spec: 2^(floor(log2(16384)/2)) = 128, m_p = min(256, M) = 128
    L = (n - sink - 512) // M
    A = M * L

    # Realistic Qwen3.8 QK-normed keys & queries (||k|| ~ sqrt(256)=16, ||q|| ~ 16):
    # - 192 NoPE dims live mostly in a rank-24 semantic subspace
    # - 64 RoPE dims rotated by Qwen3.8 split-half pRoPE (theta=1e7)
    # - Head 0 is a LOUD local recency head (5x norm on fast RoPE dims 0..15)
    # - Heads 1..3 hunt 3 buried needles at 15%, 50%, 82% depth (needle logit ~ 18!)
    U_nope = rng.standard_normal((24, 192)) / math.sqrt(24)
    K_raw = np.zeros((n, d), dtype=np.float64)
    K_raw[:, 64:] = 10.0 * (rng.standard_normal((n, 24)) @ U_nope) + 0.4 * rng.standard_normal((n, 192))
    K_raw[:, :64] = 2.0 * rng.standard_normal((n, 64))
    # Sinks [0, 64) have strong bias key
    K_raw[:sink, 64:] *= 1.5

    needle_pos = [int(0.15 * A) + sink, int(0.50 * A) + sink, int(0.82 * A) + sink]
    needle_dirs = []
    for p in needle_pos:
        v = np.zeros(d)
        v[64:] = rng.standard_normal(24) @ U_nope
        v[64:] /= np.linalg.norm(v[64:])
        v[20:32] = 0.1 * rng.standard_normal(12)
        v[52:64] = 0.1 * rng.standard_normal(12)
        v /= np.linalg.norm(v)
        K_raw[p] = 18.0 * v  # QK-normed needle key (norm 18)
        needle_dirs.append(v)

    K_all = apply_qwen38_prope(K_raw, np.arange(n))
    # Realistic values with non-zero mean + semantic signal (so ||y_gt|| ~ 1.0)
    V_all = 0.5 + rng.standard_normal((n, d)) / math.sqrt(d)
    for i, p in enumerate(needle_pos):
        V_all[p] = 3.0 * needle_dirs[i]

    # Prefill query cloud (2000 queries per head, scaled by 1/sqrt(d)=1/16)
    Q_prefill = np.zeros((G, 2000, d))
    pos_q = rng.integers(sink, n, size=2000)
    # Head 0: LOUD local recency head (huge energy in fast RoPE dims 0..15!)
    q0_raw = np.zeros((2000, d))
    q0_raw[:, :16] = 12.0 * rng.standard_normal((2000, 16))
    q0_raw[:, 32:48] = 12.0 * rng.standard_normal((2000, 16))
    q0_raw[:, 64:] = 0.5 * rng.standard_normal((2000, 192))
    Q_prefill[0] = apply_qwen38_prope(q0_raw, pos_q) / math.sqrt(d)
    for g in range(1, G):
        qg_raw = np.zeros((2000, d))
        qg_raw[:, 64:] = 10.0 * (rng.standard_normal((2000, 24)) @ U_nope) + 0.2 * rng.standard_normal((2000, 192))
        qg_raw[:, 16:32] = 1.0 * rng.standard_normal((2000, 16))
        qg_raw[:, 48:64] = 1.0 * rng.standard_normal((2000, 16))
        Q_prefill[g] = apply_qwen38_prope(qg_raw, pos_q) / math.sqrt(d)

    Q_dec = np.zeros((G, d))
    Q_dec[0] = Q_prefill[0, -1]
    for idx_n, g in enumerate([1, 2, 3]):
        q_raw = np.zeros((1, d))
        q_raw[0] = 18.0 * needle_dirs[idx_n]  # logit = 18*18/16 = 20.25!
        Q_dec[g] = apply_qwen38_prope(q_raw, np.array([n - 1]))[0] / math.sqrt(d)
    for g in [4, 5]:
        Q_dec[g] = Q_prefill[g, -1]

    Sq_raw = np.mean([Q_prefill[g].T @ Q_prefill[g] / 2000.0 for g in range(G)], axis=0)
    Sq_bal = np.mean([
        (Q_prefill[g].T @ Q_prefill[g] / 2000.0) / max(np.trace(Q_prefill[g].T @ Q_prefill[g] / 2000.0) / d, 1e-8)
        for g in range(G)
    ], axis=0)

    print("=== V3 D=256 pRoPE=0.25 + Loud Local Head GQA Stress Test (n=16384, M=128, m_p=128 exact V3 spec, N_rows=512) ===")
    for sq_name, Sq in [("Raw_Sq", Sq_raw), ("Bal_Sq", Sq_bal)]:
        for mode in [0, 1, 2]:
            idx = build_v3_index(K_all[sink : sink + A], Sq, r=32, M=M, prope_mode=mode, m_drop=8)
            res = v3_attend_and_certify(idx, K_all, V_all, Q_dec, sink=sink, m_p=128, N_rows=512)
            hits = sum(1 for p in needle_pos if (p - sink) in res["R_cold"])
            b8_sound = all(res["rel_err"][g] <= res["B8"][g] + 1e-12 for g in range(G))
            print(
                f"  {sq_name} mode={mode}: needle_hits={hits}/3  "
                f"needle_head_err={res['rel_err'][1:4].max():.6f}  "
                f"all_head_err={res['rel_err'].max():.5f}  "
                f"mean_se={res['se'].mean():.5f}  "
                f"e8_needle={res['e8_max'][1:4].max():.3f}  "
                f"B8_sound={b8_sound}"
            )

    # Check exact HT unbiasedness of Z_hat over 400 Monte Carlo draws
    idx = build_v3_index(K_all[sink : sink + A], Sq_bal, r=32, M=M, prope_mode=1)
    z_hats, y_hats = [], []
    for seed in range(400):
        r0 = v3_attend_and_certify(idx, K_all, V_all, Q_dec, sink=sink, m_p=128, N_rows=512, rng_seed=seed)
        z_hats.append(r0["Z_hat_gtshift"])
        y_hats.append(r0["y_hat"])
    z_rel_bias = np.max(np.abs(np.mean(z_hats, axis=0) - r0["Z_true"]) / r0["Z_true"])
    y_rel_bias = np.max(np.linalg.norm(np.mean(y_hats, axis=0) - r0["y_gt"], axis=1) / np.linalg.norm(r0["y_gt"], axis=1))
    print(f"=== HT SNIS 400-draw MC check: Z_rel_bias={z_rel_bias:.6f}  y_rel_bias={y_rel_bias:.6f} ===")
    assert z_rel_bias < 0.01 and y_rel_bias < 0.01
    print("VERIFY_V3_PROPE_OK")


if __name__ == "__main__":
    main()
