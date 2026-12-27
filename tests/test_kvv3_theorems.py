"""Rigorous pytest verification suite for Stephane Fourdrinier's V3 equations."""

from __future__ import annotations

import math
import numpy as np
import pytest

from kvv3 import (
    ConformalAuditor,
    beta_fn,
    build_block_stats,
    build_taylor_record,
    byte_accounting,
    certify_b0,
    certify_b8,
    compute_layout,
    content_hash,
    exact_attention,
    exact_variance_metrics,
    fit_whitened_svd,
    multihead_output_bound,
    score_blocks_mgf,
    score_sketch,
    select_primary_blocks,
    v3_attention_gqa,
)


def test_whitened_svd_gram_matches_direct_svd():
    rng = np.random.default_rng(42)
    A, d, r = 1024, 128, 16
    K = rng.normal(0.0, 1.0, size=(A, d))
    Q = rng.normal(0.0, 1.0, size=(256, d))
    Q[:, :16] *= 5.0

    sk_gram = fit_whitened_svd(K, Q_sample=Q, r=r, method="gram")
    sk_svd = fit_whitened_svd(K, Q_sample=Q, r=r, method="svd")

    np.testing.assert_allclose(sk_gram.singular_values, sk_svd.singular_values, rtol=1e-7, atol=1e-7)
    X = rng.normal(0.0, 0.2, size=(6, d))
    _, s_gram = score_sketch(sk_gram, X)
    _, s_svd = score_sketch(sk_svd, X)
    max_diff = float(np.max(np.abs(s_gram - s_svd)))
    assert max_diff < 1e-3, f"Gram vs direct SVD score mismatch: {max_diff}"


def test_whitened_svd_full_rank_exact_up_to_int8():
    rng = np.random.default_rng(7)
    A, d = 512, 64
    K = rng.normal(0.0, 1.0, size=(A, d))
    Q = rng.normal(0.0, 1.0, size=(200, d))
    Q[:, :8] *= 4.0

    sk = fit_whitened_svd(K, Q_sample=Q, r=d, method="gram")
    X = rng.normal(0.0, 0.15, size=(4, d))
    zeta, s_tilde = score_sketch(sk, X)
    s_exact = X @ K.T

    for h in range(4):
        err = np.max(np.abs(s_tilde[h] - s_exact[h]))
        bound = 0.5 * float(np.sum(np.abs(zeta[h]))) + 1e-9
        assert err <= bound, f"Full-rank INT8 error {err} exceeded theoretical bound {bound}"
        corr = float(np.corrcoef(s_tilde[h], s_exact[h])[0, 1])
        assert corr > 0.9999


def test_query_whitening_beats_isotropic_svd():
    rng = np.random.default_rng(123)
    A, d, r = 2048, 128, 16
    # Keys have large distractor variance in dims [16:64], moderate signal in dims [:16]
    K = rng.normal(0.0, 0.5, size=(A, d))
    K[:, 16:64] *= 6.0
    # Queries concentrate strongly in dims [:16], tiny energy elsewhere
    Q = rng.normal(0.0, 0.01, size=(512, d))
    Q[:, :16] *= 200.0

    sk_white = fit_whitened_svd(K, Q_sample=Q, r=r)
    sk_iso = fit_whitened_svd(K, Sigma_Q=np.eye(d), r=r)

    X_test = rng.normal(0.0, 0.01, size=(16, d))
    X_test[:, :16] *= 200.0
    s_exact = X_test @ K.T
    _, s_white = score_sketch(sk_white, X_test)
    _, s_iso = score_sketch(sk_iso, X_test)

    rmse_white = float(np.sqrt(np.mean((s_white - s_exact) ** 2)))
    rmse_iso = float(np.sqrt(np.mean((s_iso - s_exact) ** 2)))
    assert rmse_white < 0.1 * rmse_iso, f"Whitening should dominate: white={rmse_white}, iso={rmse_iso}"


@pytest.mark.parametrize("d", [128, 256])
def test_layout_and_sublinear_byte_cap(d):
    ratios = []
    for n in [16384, 32768, 65536, 131072, 262144, 524288, 1048576]:
        lay = compute_layout(n=n, d=d, f=0.25)
        assert lay.M == (1 << (int(math.floor(math.log2(n))) // 2))
        assert lay.A == lay.M * lay.L
        assert lay.A + lay.H_len == n
        assert lay.H_len >= max(512, lay.M)
        assert lay.m_p == min(256, lay.M)
        assert lay.nu_star == min(128, lay.M - lay.m_p)
        assert 1 <= lay.S < lay.N_rows < lay.m_p * lay.L
        assert lay.S == lay.N_rows // 4
        assert lay.C(lay.nu_star) + (4 * d + 4) * lay.N_rows <= lay.B_cap
        ratios.append(lay.B_cap / (4 * d * lay.A))
    for prev, curr in zip(ratios[1:-1], ratios[2:]):
        assert curr < prev


def test_mgf_block_proxy_matches_gaussian_expectation():
    rng = np.random.default_rng(11)
    M, L, d, r = 16, 256, 64, 8
    K = rng.normal(0.0, 0.4, size=(M * L, d))
    sk = fit_whitened_svd(K, r=r)
    stats = build_block_stats(sk.K8, M=M, L=L)
    x = rng.normal(0.0, 0.1, size=(1, d))
    _, phi = score_blocks_mgf(sk.mu_K, stats, x, sk.Phi)

    _, s_tilde = score_sketch(sk, x)
    emp_lse = np.array([
        np.log(np.sum(np.exp(s_tilde[0, b * L : (b + 1) * L])))
        for b in range(M)
    ])
    np.testing.assert_allclose(phi[0], emp_lse, atol=0.15)


def test_mgf_gqa_anti_starvation_and_variance_sensitivity():
    rng = np.random.default_rng(19)
    M, L, d, r = 64, 128, 128, 16
    A = M * L
    K = rng.normal(0.0, 0.3, size=(A, d))
    needle_dir = rng.normal(0.0, 1.0, size=(d,))
    needle_dir /= np.linalg.norm(needle_dir)
    K[37 * L : 37 * L + 8] += 4.5 * needle_dir[None, :]
    distractor_dir = rng.normal(0.0, 1.0, size=(d,))
    distractor_dir /= np.linalg.norm(distractor_dir)
    K[5 * L : 5 * L + 8] += 4.5 * distractor_dir[None, :]

    X = np.vstack([8.0 * distractor_dir, 1.2 * needle_dir])
    sk = fit_whitened_svd(K, Q_sample=X, r=r)
    stats = build_block_stats(sk.K8, M=M, L=L)
    _, phi = score_blocks_mgf(sk.mu_K, stats, X, sk.Phi)
    top_blocks, _ = select_primary_blocks(phi, m_p=4)
    assert 5 in top_blocks
    assert 37 in top_blocks, "Per-head softmax before max_h must prevent GQA head starvation"


def test_defensive_proposal_properties_and_exact_variance():
    rng = np.random.default_rng(2026)
    n, d, G = 4096, 64, 3
    K = rng.normal(0.0, 0.5, size=(n, d))
    V = rng.normal(0.0, 1.0, size=(n, d)) + 0.5
    X = rng.normal(0.0, 0.25, size=(G, d))

    lay = compute_layout(n=n, d=d, f=0.25, min_hot=256, allow_small_n=True)
    from kvv3.block_proxy import V3Layout
    lay_small_mp = V3Layout(
        n=lay.n, d=lay.d, r=lay.r, f=lay.f,
        M=lay.M, L=lay.L, A=lay.A, H_len=lay.H_len,
        m_p=max(4, lay.M // 4), nu_star=4,
        C_nu_star=lay.C_nu_star, B_cap=lay.B_cap,
        N_rows=256, S=64,
    )
    sk = fit_whitened_svd(K[:lay.A], Q_sample=X, r=lay.r)
    stats = build_block_stats(sk.K8, M=lay.M, L=lay.L)

    res = v3_attention_gqa(
        K, V, X, sketch=sk, stats=stats, layout=lay_small_mp,
        seed=0, allow_dynamic_open=False, return_pi_full=True,
    )
    pi_full = res.pi_full
    assert pi_full is not None
    T_idx = res.T_indices
    R_cold = res.R_indices[res.R_indices < lay.A]
    T_size = T_idx.size

    # Exact normalization, zero on R, defensive floor pi(i) >= 0.1 / |T|
    assert np.all(pi_full[R_cold] == 0.0)
    assert math.isclose(float(np.sum(pi_full[T_idx])), 1.0, rel_tol=1e-12, abs_tol=1e-12)
    assert float(np.min(pi_full[T_idx])) >= 0.1 / T_size - 1e-15

    y_true = exact_attention(K, V, X[0])
    logits0 = K @ X[0]
    m0 = float(np.max(logits0))
    w0 = np.exp(logits0 - m0)
    Z_true = float(np.sum(w0))
    N_true = w0 @ V

    theo = exact_variance_metrics(K, V, X[0], res.R_indices, T_idx, pi_full[T_idx], S=lay_small_mp.S)

    n_trials = 4000
    deltas = np.empty(n_trials)
    weighted_l2_sqs = np.empty(n_trials)
    Z_hats = np.empty(n_trials)
    N_hats = np.empty((n_trials, d))
    se_sqs = np.empty(n_trials)
    actual_l2_sqs = np.empty(n_trials)

    w_R = w0[res.R_indices]
    Z_R = float(np.sum(w_R))
    N_R = w_R @ V[res.R_indices]

    pi_T = pi_full[T_idx]
    cdf = np.cumsum(pi_T)
    cdf[-1] = 1.0
    mc_rng = np.random.default_rng(999)
    S = lay_small_mp.S

    for t in range(n_trials):
        u = mc_rng.random(S)
        picks = np.searchsorted(cdf, u, side="right")
        picks = np.minimum(picks, T_size - 1)
        J = T_idx[picks]
        pis = pi_T[picks]
        ht = w0[J] / (S * pis)
        Zh = Z_R + float(np.sum(ht))
        Nh = N_R + ht @ V[J]
        yh = Nh / Zh
        Z_hats[t] = Zh
        N_hats[t] = Nh
        delta = Zh / Z_true - 1.0
        deltas[t] = delta
        l2_sq = float(np.sum((yh - y_true) ** 2))
        actual_l2_sqs[t] = l2_sq
        weighted_l2_sqs[t] = ((1.0 + delta) ** 2) * l2_sq
        psi = (ht / Zh)[:, None] * (V[J] - yh[None, :])
        se_sqs[t] = (S * float(np.sum(psi * psi)) - float(np.sum(np.sum(psi, axis=0) ** 2))) / (S - 1)

    # Strict statistical unbiasedness z-test (< 3.5 sigma)
    z_Z = abs(float(np.mean(Z_hats)) - Z_true) / (float(np.std(Z_hats)) / math.sqrt(n_trials))
    assert z_Z < 3.5, f"Z_hat biased: z={z_Z:.2f}"
    N_err = float(np.linalg.norm(np.mean(N_hats, axis=0) - N_true))
    N_se = float(np.sqrt(np.sum(np.var(N_hats, axis=0)) / n_trials))
    assert N_err < 3.5 * N_se, f"N_hat biased: err={N_err:.3f}, se={N_se:.3f}"

    # Exact E[Delta^2 | F] == (tau^2 / S) (exp(D_2) - 1)
    assert math.isclose(float(np.mean(deltas ** 2)), theo["E_Delta_sq"], rel_tol=0.10)
    # Exact E[(1+Delta)^2 ||y_hat - y||_2^2 | F] == (tau^2 / S) tr(Cov_pi[g_I (v_I - y)])
    assert math.isclose(float(np.mean(weighted_l2_sqs)), theo["E_weighted_l2_sq"], rel_tol=0.10)
    # Empirical se_hat^2 tracks true MSE closely
    assert math.isclose(float(np.mean(se_sqs)), float(np.mean(actual_l2_sqs)), rel_tol=0.12)


def test_dynamic_block_opening_respects_nu_star_cap():
    rng = np.random.default_rng(77)
    n, d, G = 8192, 64, 2
    K = rng.normal(0.0, 0.4, size=(n, d))
    V = rng.normal(0.0, 1.0, size=(n, d))
    X = rng.normal(0.0, 0.2, size=(G, d))
    from kvv3.block_proxy import V3Layout
    lay = V3Layout(
        n=n, d=d, r=8, f=0.25,
        M=64, L=120, A=7680, H_len=512,
        m_p=16, nu_star=5,
        C_nu_star=0, B_cap=0, N_rows=128, S=32,
    )
    res = v3_attention_gqa(K, V, X, layout=lay, seed=123, allow_dynamic_open=True)
    assert res.extra_opened <= lay.nu_star
    assert np.all(res.sampled_pi >= 0.1 / res.T_indices.size - 1e-15)


def test_beta_fn_properties():
    assert math.isclose(beta_fn(0.0), 0.5, rel_tol=1e-12)
    assert math.isclose(beta_fn(1e-7), 0.5 + 1e-7 / 6.0, rel_tol=1e-12)
    bs = np.linspace(-5.0, 5.0, 201)
    vals = beta_fn(bs)
    assert np.all(vals > 0.0)
    assert np.all(np.diff(vals) >= -1e-12)


def test_rho_star_exact_identity():
    rng = np.random.default_rng(314)
    A, d = 512, 64
    K_A = rng.normal(0.0, 0.5, size=(A, d))
    a = rng.normal(0.0, 0.3, size=(d,))
    x = a + rng.normal(0.0, 0.15, size=(d,))

    la = K_A @ a
    pa = np.exp(la - np.max(la))
    pa /= np.sum(pa)
    c_star = pa @ K_A
    u = x - a
    t = (K_A - c_star[None, :]) @ u
    lhs = float(np.sum(pa * (np.exp(t) - 1.0 - t)))

    lx = K_A @ x
    px = np.exp(lx - np.max(lx))
    px /= np.sum(px)
    kl = float(np.sum(pa * (np.log(pa) - np.log(px))))
    rhs = math.expm1(kl)
    assert math.isclose(lhs, rhs, rel_tol=1e-11, abs_tol=1e-12)


def test_b0_certificate_soundness_zero_violations():
    rng = np.random.default_rng(555)
    A, H, d = 1024, 64, 64
    K = rng.normal(0.0, 0.35, size=(A + H, d))
    V = rng.normal(0.0, 1.0, size=(A + H, d)) + 0.5
    K_A, V_A = K[:A], V[:A]
    K_H, V_H = K[A:], V[A:]

    a = rng.normal(0.0, 0.25, size=(d,))
    rec = build_taylor_record(K_A, V_A, a=a, r0=16, K_full_for_hash=K, V_full_for_hash=V)
    chi_cur = content_hash(K, V)

    c_at_a = certify_b0(rec, K_H, V_H, x=a, chi_cur=chi_cur, K_A_for_rho=K_A)
    assert c_at_a.chi_match and c_at_a.G0
    assert c_at_a.B0 < 1e-10
    assert c_at_a.rho_star is not None and abs(c_at_a.rho_star) < 1e-12

    certified_count = 0
    for idx in range(200):
        scale = [0.005, 0.02, 0.05, 0.12][idx % 4]
        x = a + rng.normal(0.0, scale / math.sqrt(d), size=(d,))
        y_true = exact_attention(K, V, x)
        z_cand = None if (idx % 2 == 0) else (y_true + rng.normal(0.0, 0.01, size=(d,)))
        cert = certify_b0(rec, K_H, V_H, x=x, z=z_cand, chi_cur=chi_cur)
        assert cert.chi_match
        if cert.G0:
            certified_count += 1
            y_norm = float(np.linalg.norm(y_true))
            assert y_norm > 0.0
            rel_err = float(np.linalg.norm(cert.z - y_true)) / y_norm
            assert rel_err <= cert.B0 + 1e-11, f"B0 VIOLATION: rel_err={rel_err} > B0={cert.B0}"
    assert certified_count >= 150

    K_bad = K.copy()
    K_bad[0, 0] += 1e-6
    assert content_hash(K_bad, V) != rec.chi_rec


def test_b8_certificate_soundness_zero_violations():
    rng = np.random.default_rng(888)
    n, d = 1024, 64
    # Realistic concentrated attention (sharper logits so R captures dominant mass)
    K = rng.normal(0.0, 0.8, size=(n, d))
    V = rng.normal(0.0, 0.4, size=(n, d)) + 0.5
    Q_sample = rng.normal(0.0, 0.6, size=(128, d))

    sk = fit_whitened_svd(K, Q_sample=Q_sample, r=d)
    chi_rec = content_hash(K, V)

    certified_count = 0
    for idx in range(200):
        x = rng.normal(0.0, 0.7, size=(d,))
        y_true = exact_attention(K, V, x)
        _, s_tilde = score_sketch(sk, x)

        hot = np.arange(n - 64, n)
        top_cold = np.argsort(-s_tilde[: n - 64])[:128]
        R_idx = np.sort(np.unique(np.concatenate([hot, top_cold])))
        mask_R = np.zeros(n, dtype=bool)
        mask_R[R_idx] = True
        T_idx = np.flatnonzero(~mask_R)

        exact_T = K[T_idx] @ x
        e_8 = float(np.max(np.abs(s_tilde[T_idx] - exact_T))) + 1e-12
        z_cand = None if (idx % 2 == 0) else (y_true + rng.normal(0.0, 0.005, size=(d,)))

        cert = certify_b8(
            K_R=K[R_idx], V_R=V[R_idx], V_T=V[T_idx],
            x=x, s_tilde_T=s_tilde[T_idx], e_8=e_8, z=z_cand,
            chi_cur=chi_rec, chi_rec=chi_rec,
        )
        if cert.G8:
            certified_count += 1
            y_norm = float(np.linalg.norm(y_true))
            assert y_norm > 0.0
            rel_err = float(np.linalg.norm(cert.z - y_true)) / y_norm
            assert rel_err <= cert.B8 + 1e-11, f"B8 VIOLATION: rel_err={rel_err} > B8={cert.B8}"
    assert certified_count >= 180


def test_multihead_wo_projection_bound():
    rng = np.random.default_rng(101)
    G, d_head, d_model = 6, 64, 256
    for _ in range(50):
        W_heads = [rng.normal(0.0, 0.1, size=(d_model, d_head)) for _ in range(G)]
        y_heads = rng.normal(0.0, 1.0, size=(G, d_head))
        eta = rng.uniform(0.01, 0.3, size=(G,))
        noise = rng.normal(0.0, 1.0, size=(G, d_head))
        noise /= np.linalg.norm(noise, axis=1, keepdims=True)
        z_heads = y_heads + (eta * 0.95 * np.linalg.norm(y_heads, axis=1))[:, None] * noise

        actual = float(np.linalg.norm(sum(W @ (y - z) for W, y, z in zip(W_heads, y_heads, z_heads))))
        bound = multihead_output_bound(W_heads, z_heads, eta)
        assert actual <= bound + 1e-11


def test_byte_accounting_formulas():
    lay = compute_layout(n=131072, d=128, f=0.25)
    acc = byte_accounting(
        d=128, H_len=lay.H_len, A=lay.A,
        C_idx=lay.C(0), N_rows=lay.N_rows,
        r0_per_head=[16, 16, 16], n_8=lay.N_rows,
        flag_rd=1, flag_ver=1, flag_8=0, I_aud=0,
    )
    expected_rec0 = 3 * (8 * (4 * 128 + 3 * 128 * 16 + 9) + 33)
    assert acc["rec_0_total"] == expected_rec0
    assert acc["B_read"] < acc["dense_bytes"] * 0.2


def test_conformal_auditor_finite_sample_bound():
    aud = ConformalAuditor(p_aud=1.0 / 8.0, alpha_star=0.1, gamma=0.04, seed=2026)
    rng = np.random.default_rng(2026)
    T = 4000
    for t in range(T):
        drift = 0.04 * math.sin(2.0 * math.pi * t / 1000.0)
        p_miss = float(np.clip(aud.alpha + drift, 0.0, 1.0))
        miss = bool(rng.random() < p_miss)
        aud.step(miss=miss)

    bound = aud.deviation_bound(T=T, delta=0.05)
    err = abs(aud.empirical_miss_rate - aud.alpha_star)
    assert err <= bound, f"Empirical miss err {err:.4f} exceeded finite-sample bound {bound:.4f}"


def test_v3_end_to_end_needle_retrieval_d128_and_d256():
    rng = np.random.default_rng(404)
    for d, G in [(128, 3), (256, 6)]:
        n = 16384
        K = rng.normal(0.0, 0.4, size=(n, d))
        V = rng.normal(0.0, 0.5, size=(n, d))
        basis = rng.normal(0.0, 1.0, size=(d, d // 4))
        Q_hist = (rng.normal(0.0, 0.25, size=(512, d // 4)) @ basis.T) / math.sqrt(d // 4)
        X = (rng.normal(0.0, 0.3, size=(G, d // 4)) @ basis.T) / math.sqrt(d // 4)

        for h, frac in enumerate([0.15, 0.50, 0.82]):
            pos = int(frac * (n - 1024))
            x_unit = X[h] / np.linalg.norm(X[h])
            K[pos] = 12.0 * x_unit
            V[pos] = (h + 1) * 3.0 * np.ones(d) / math.sqrt(d)

        lay = compute_layout(n=n, d=d, f=0.25)
        res = v3_attention_gqa(K, V, X, layout=lay, Q_sample=Q_hist, seed=1)
        y_true = exact_attention(K, V, X)

        for h in range(3):
            rel_err = float(np.linalg.norm(res.y_hat[h] - y_true[h])) / float(np.linalg.norm(y_true[h]))
            assert rel_err < 0.05, f"d={d} head {h} needle retrieval rel_err={rel_err:.4f}"
