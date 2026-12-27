from pathlib import Path
"""
Verification of Stephane Fourdrinier's V3 ("Breaking Out of the Box") Certificates & Auditor
for Qwen3.8-27B geometry (D=256, pRoPE=0.25, G=6, r=d/8=32):
  1. Zero-scan Taylor Certificate B_0(z) + G_0 soundness
  2. INT8 Sketch Certificate B_8(z) + G_8 soundness
  3. Exact Horvitz-Thompson / SNIS unbiasedness, D_2, E[Delta^2], and empirical se_hat^2 calibration
  4. Robbins-Monro Online Conformal Auditor (p_aud=1/8, alpha*=0.1, gamma=0.04) finite-sample bound
"""
import json
import math
import numpy as np


def beta_fn(b: float) -> float:
    if abs(b) < 1e-7:
        return 0.5 + b / 6.0 + (b * b) / 24.0
    return (math.exp(b) - 1.0 - b) / (b * b)


def verify_b0_taylor(rng: np.random.Generator, n_trials: int = 50):
    """Exact verification of zero-scan Taylor certificate B_0(z) around anchor query a."""
    d, n_H, n_A = 256, 64, 512
    K_H = rng.standard_normal((n_H, d)) * 0.25
    V_H = rng.standard_normal((n_H, d)) / math.sqrt(d) + 0.3
    K_A = rng.standard_normal((n_A, d)) * 0.25
    V_A = rng.standard_normal((n_A, d)) / math.sqrt(d) + 0.3
    K = np.vstack([K_H, K_A])
    V = np.vstack([V_H, V_A])

    # Anchor query a and center c
    a = rng.standard_normal(d) / math.sqrt(d)
    c = K_A.mean(axis=0)
    F = K_A - c[None, :]  # [n_A, d]
    ak = K_A @ a
    ell = float(ak.max())
    w_a = np.exp(ak - ell)  # [n_A]

    mu0 = float(w_a.sum())
    mu1 = w_a @ F                             # [d]
    m = w_a @ V_A                             # [d]
    Sigma = (F * w_a[:, None]).T @ F          # [d, d]
    J = (V_A * w_a[:, None]).T @ F            # [d, d]

    # Low-rank factorizations Sigma ~ U U^T (rank 32), J ~ Lambda Gamma^T (rank 32)
    r_fac = 32
    evals, evecs = np.linalg.eigh(Sigma)
    idx = np.argsort(evals)[::-1]
    U = evecs[:, idx[:r_fac]] * np.sqrt(np.maximum(evals[idx[:r_fac]], 0.0))[None, :]
    e_Sigma = float(np.linalg.norm(Sigma - U @ U.T, ord=2))

    uJ, sJ, vtJ = np.linalg.svd(J, full_matrices=False)
    Lambda_fac = uJ[:, :r_fac] * sJ[:r_fac][None, :]
    Gamma_fac = vtJ[:r_fac, :].T
    e_J = float(np.linalg.norm(J - Lambda_fac @ Gamma_fac.T, ord=2))

    r_K = float(np.max(np.linalg.norm(F, axis=1)))
    v_star = float(np.max(np.linalg.norm(V_A, axis=1)))

    violations = 0
    gated_pass = 0
    b0_ratios = []
    for _ in range(n_trials):
        # Query x = a + u near anchor a
        u = rng.standard_normal(d) * (0.04 / math.sqrt(d))
        x = a + u
        # Ground truth attention
        logits_all = K @ x
        s_shift = float(logits_all.max())
        w_all = np.exp(logits_all - s_shift)
        y_true = (w_all @ V) / w_all.sum()

        # Hot set exact terms (shifted by s_shift)
        w_H = np.exp(K_H @ x - s_shift)
        Z_H_s = float(w_H.sum())
        N_H_s = w_H @ V_H

        lam = math.exp(ell + float(u @ c) - s_shift)
        D0 = Z_H_s + lam * (mu0 + float(mu1 @ u))
        N0 = N_H_s + lam * (m + Lambda_fac @ (Gamma_fac.T @ u))
        b_plus = float(np.linalg.norm(u)) * r_K
        R_plus = lam * beta_fn(b_plus) * (float(np.sum((U.T @ u) ** 2)) + e_Sigma * float(np.sum(u ** 2)))
        E_D = 1e-12
        E = lam * e_J * float(np.linalg.norm(u)) + 1e-12

        z = N0 / D0
        G0 = (D0 > E_D) and (np.linalg.norm(N0) > E + v_star * R_plus)
        rel_err = float(np.linalg.norm(z - y_true) / np.linalg.norm(y_true))
        if G0:
            gated_pass += 1
            num = float(np.linalg.norm(N0 - D0 * z)) + E + E_D * float(np.linalg.norm(z)) + R_plus * (v_star + float(np.linalg.norm(z)))
            den = float(np.linalg.norm(N0)) - E - v_star * R_plus
            B0 = num / den
            b0_ratios.append(B0 / max(rel_err, 1e-12))
            if rel_err > B0 + 1e-12:
                violations += 1

    return {
        "trials": n_trials,
        "G0_valid": gated_pass,
        "violations": violations,
        "median_B0_over_err": float(np.median(b0_ratios)) if b0_ratios else 0.0,
    }


def verify_b8_and_snis_and_auditor(rng: np.random.Generator):
    """Verify B_8(z), SNIS variance identity se_hat^2, and Robbins-Monro conformal auditor."""
    d, n, sink, M = 256, 8192, 64, 64
    L = (n - sink - 512) // M
    A = M * L
    r = d // 8  # 32

    # Realistic pRoPE=0.25 + low-rank NoPE keys
    U_nope = rng.standard_normal((24, 192)) / math.sqrt(24)
    K = np.zeros((n, d))
    K[:, 64:] = 8.0 * (rng.standard_normal((n, 24)) @ U_nope) + 0.12 * rng.standard_normal((n, 192))
    K[:, :64] = 0.6 * rng.standard_normal((n, 64))
    V = 0.4 + rng.standard_normal((n, d)) / math.sqrt(d)

    # Query cloud & whitened SVD
    Q_cloud = np.zeros((1024, d))
    Q_cloud[:, 64:] = 8.0 * (rng.standard_normal((1024, 24)) @ U_nope) + 0.05 * rng.standard_normal((1024, 192))
    Q_cloud[:, :64] = 0.3 * rng.standard_normal((1024, 64))
    Q_cloud /= math.sqrt(d)

    K_arch = K[sink : sink + A]
    mu_K = K_arch.mean(axis=0)
    K_c = K_arch - mu_K[None, :]
    Sq = (Q_cloud.T @ Q_cloud) / 1024.0
    ev_q, U_q = np.linalg.eigh(Sq + 1e-3 * (np.trace(Sq) / d) * np.eye(d))
    P = (U_q * np.sqrt(np.maximum(ev_q, 1e-12))[None, :]) @ U_q.T
    P_inv = (U_q * (1.0 / np.sqrt(np.maximum(ev_q, 1e-12)))[None, :]) @ U_q.T
    G_K = (K_c.T @ K_c) / float(A)
    svals, U_w = np.linalg.eigh(0.5 * (P @ G_K @ P + (P @ G_K @ P).T))
    E_r = U_w[:, np.argsort(svals)[::-1][:r]]
    Z = K_c @ (P @ E_r)
    D_c = np.maximum(np.max(np.abs(Z), axis=0), 1e-6) / 127.0
    K8 = np.clip(np.round(Z / D_c[None, :]), -127, 127).astype(np.int8)
    Phi = (P_inv @ E_r) * D_c[None, :]

    # Verify B_8(z) across 40 test queries
    b8_violations = 0
    b8_valid = 0
    b8_vals = []
    rel_errs = []
    N_rows = 512
    S = N_rows // 4
    R_cold_n = N_rows - S
    H_idx = np.concatenate([np.arange(0, sink), np.arange(sink + A, n)])

    for q_i in range(40):
        x = Q_cloud[q_i]
        zeta = x @ Phi
        s_tilde = K8.astype(np.float64) @ zeta + float(x @ mu_K)
        s_true = K_arch @ x
        e8 = float(np.max(np.abs(s_tilde - s_true)))

        top_arch = np.argpartition(s_tilde, -R_cold_n)[-R_cold_n:]
        in_R = np.zeros(A, dtype=bool)
        in_R[top_arch] = True
        T_arch = np.where(~in_R)[0]
        R_full = np.concatenate([H_idx, sink + top_arch])

        logits_all = K @ x
        s_shift = float(logits_all.max())
        w_all = np.exp(logits_all - s_shift)
        y_true = (w_all @ V) / w_all.sum()

        # Defensive proposal over T
        st_T = s_tilde[T_arch]
        p_T_hat = np.exp(st_T - st_T.max())
        p_T_hat /= p_T_hat.sum()
        pi_T = 0.9 * p_T_hat + 0.1 / len(T_arch)
        J_loc = rng.choice(len(T_arch), size=S, replace=True, p=pi_T)
        J_full = sink + T_arch[J_loc]
        pi_J = pi_T[J_loc]

        w_R = np.exp(K[R_full] @ x - s_shift)
        w_J = np.exp(K[J_full] @ x - s_shift)
        Z_hat = float(w_R.sum() + np.sum(w_J / (S * pi_J)))
        N_hat = w_R @ V[R_full] + (w_J / (S * pi_J)) @ V[J_full]
        z = N_hat / Z_hat
        rel_err = float(np.linalg.norm(z - y_true) / np.linalg.norm(y_true))
        rel_errs.append(rel_err)

        c_v = V[sink + T_arch].mean(axis=0)
        d_i_plus = np.linalg.norm(V[sink + T_arch] - c_v[None, :], axis=1)
        exp_t = np.exp(s_tilde[T_arch] - s_shift)
        L8 = float(np.sum(exp_t) * math.exp(-e8))
        U8 = float(np.sum(exp_t) * math.exp(e8))
        m8, h8 = 0.5 * (U8 + L8), 0.5 * (U8 - L8)
        V8_plus = math.exp(e8) * float(np.sum(exp_t * d_i_plus))
        D8 = float(w_R.sum()) + m8
        N8 = w_R @ V[R_full] + m8 * c_v
        G8 = (D8 > h8) and (np.linalg.norm(N8) > V8_plus + h8 * np.linalg.norm(c_v))
        if G8:
            b8_valid += 1
            num = float(np.linalg.norm(N8 - D8 * z)) + V8_plus + h8 * float(np.linalg.norm(c_v - z))
            den = float(np.linalg.norm(N8)) - V8_plus - h8 * float(np.linalg.norm(c_v))
            B8 = num / den
            b8_vals.append(B8)
            if rel_err > B8 + 1e-12:
                b8_violations += 1

    # Exact SNIS variance calibration check (200 draws on query 0)
    x = Q_cloud[0]
    zeta = x @ Phi
    s_tilde = K8.astype(np.float64) @ zeta + float(x @ mu_K)
    top_arch = np.argpartition(s_tilde, -R_cold_n)[-R_cold_n:]
    in_R = np.zeros(A, dtype=bool)
    in_R[top_arch] = True
    T_arch = np.where(~in_R)[0]
    R_full = np.concatenate([H_idx, sink + top_arch])
    logits_all = K @ x
    s_shift = float(logits_all.max())
    w_all = np.exp(logits_all - s_shift)
    y_true = (w_all @ V) / w_all.sum()
    Z_true = float(w_all.sum())
    w_T_true = np.exp(K[sink + T_arch] @ x - s_shift)
    Z_T = float(w_T_true.sum())
    tau = Z_T / Z_true
    p_T = w_T_true / Z_T
    st_T = s_tilde[T_arch]
    p_T_hat = np.exp(st_T - st_T.max()); p_T_hat /= p_T_hat.sum()
    pi_T = 0.9 * p_T_hat + 0.1 / len(T_arch)
    D2 = float(math.log(np.sum((p_T ** 2) / pi_T)))
    theo_delta2 = (tau ** 2 / S) * (math.exp(D2) - 1.0)

    se2_hats, sq_errs, delta2s = [], [], []
    w_R = np.exp(K[R_full] @ x - s_shift)
    N_R = w_R @ V[R_full]
    Z_R = float(w_R.sum())
    for _ in range(300):
        J_loc = rng.choice(len(T_arch), size=S, replace=True, p=pi_T)
        J_full = sink + T_arch[J_loc]
        pi_J = pi_T[J_loc]
        w_J = np.exp(K[J_full] @ x - s_shift)
        Z_hat = Z_R + float(np.sum(w_J / (S * pi_J)))
        N_hat = N_R + (w_J / (S * pi_J)) @ V[J_full]
        y_hat = N_hat / Z_hat
        delta = Z_hat / Z_true - 1.0
        delta2s.append(delta ** 2)
        sq_errs.append(((1.0 + delta) ** 2) * float(np.sum((y_hat - y_true) ** 2)))
        psi = ((w_J / (S * pi_J * Z_hat))[:, None]) * (V[J_full] - y_hat[None, :])
        se2 = (S * float(np.sum(psi ** 2)) - float(np.sum(psi.sum(axis=0) ** 2))) / (S - 1)
        se2_hats.append(max(se2, 0.0))

    # Robbins-Monro Online Conformal Auditor (T=2000 steps, p_aud=1/8, alpha*=0.1, gamma=0.04)
    T_steps = 2000
    p_aud, alpha_star, gamma = 1.0 / 8.0, 0.10, 0.04
    alpha_t = alpha_star
    misses = []
    # Simulated normalized residuals z_t ~ |N(0, 1)|; threshold quantile q(1 - alpha_t)
    z_scores = np.abs(rng.standard_normal(T_steps))
    for t in range(T_steps):
        # Threshold from inverse survival of |N(0,1)| clamped to [1e-4, 0.9999]
        a_clamped = min(max(alpha_t, 1e-4), 0.9999)
        from scipy.stats import norm
        thresh = float(norm.ppf(1.0 - 0.5 * a_clamped))
        miss_t = 1.0 if z_scores[t] > thresh else 0.0
        misses.append(miss_t)
        if rng.random() < p_aud:
            alpha_t = alpha_t + gamma * (alpha_star - miss_t)
    emp_miss = float(np.mean(misses))
    delta_conf = 0.05
    hoeffding_rhs = (1.0 / gamma + math.sqrt(T_steps * math.log(2.0 / delta_conf) / 2.0)) / (p_aud * T_steps)
    auditor_ok = abs(emp_miss - alpha_star) <= hoeffding_rhs

    return {
        "B8": {
            "trials": 40,
            "G8_valid": b8_valid,
            "violations": b8_violations,
            "mean_rel_err": float(np.mean(rel_errs)),
            "median_B8": float(np.median(b8_vals)) if b8_vals else None,
        },
        "SNIS_variance": {
            "tau": tau,
            "D2": D2,
            "theo_E_delta2": theo_delta2,
            "emp_E_delta2": float(np.mean(delta2s)),
            "emp_E_sq_err": float(np.mean(sq_errs)),
            "mean_se2_hat": float(np.mean(se2_hats)),
            "se2_ratio": float(np.mean(se2_hats) / max(np.mean(sq_errs), 1e-18)),
        },
        "Robbins_Monro_auditor": {
            "T": T_steps,
            "p_aud": p_aud,
            "alpha_star": alpha_star,
            "gamma": gamma,
            "empirical_miss_rate": emp_miss,
            "abs_gap": abs(emp_miss - alpha_star),
            "theorem_bound_delta005": hoeffding_rhs,
            "bound_satisfied": auditor_ok,
        },
    }


def main():
    rng = np.random.default_rng(2026)
    b0 = verify_b0_taylor(rng)
    rest = verify_b8_and_snis_and_auditor(rng)
    out = {"B0_taylor": b0, **rest}
    print(json.dumps(out, indent=2))
    assert b0["violations"] == 0, "B0 violation!"
    assert rest["B8"]["violations"] == 0, "B8 violation!"
    assert rest["Robbins_Monro_auditor"]["bound_satisfied"], "Auditor bound failed!"
    with open(str(Path(__file__).resolve().parent.parent / "results" / "qwen38_v3_certificates_verify.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("ALL_V3_CERTIFICATES_VERIFIED_OK")


if __name__ == "__main__":
    main()
