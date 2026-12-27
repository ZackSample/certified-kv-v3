"""Quantitative benchmark of V3 Certificates (B_0, B_8), Variance (D_2, se_hat^2), and Conformal Auditor."""
from __future__ import annotations
import json, math
import numpy as np
from kvv3 import (
    ConformalAuditor, build_taylor_record, certify_b0, certify_b8,
    compute_layout, content_hash, exact_attention, exact_variance_metrics,
    fit_whitened_svd, score_sketch, v3_attention_gqa,
)

def main() -> None:
    rng = np.random.default_rng(2026)
    out: dict = {}

    # 1. B_0 Taylor Certificate tightness vs query drift ||x - a||_2
    A, H, d = 4096, 128, 128
    K = rng.normal(0.0, 0.3, size=(A + H, d))
    V = rng.normal(0.0, 0.5, size=(A + H, d)) + 0.5
    a = rng.normal(0.0, 0.2, size=(d,))
    rec = build_taylor_record(K[:A], V[:A], a=a, r0=16, K_full_for_hash=K, V_full_for_hash=V)
    chi = content_hash(K, V)
    b0_rows = []
    for radius in [0.002, 0.005, 0.01, 0.02, 0.05]:
        certs, rels, rhos, viol = [], [], [], 0
        for _ in range(50):
            u = rng.normal(0.0, 1.0, size=(d,))
            u *= radius / np.linalg.norm(u)
            x = a + u
            y = exact_attention(K, V, x)
            c = certify_b0(rec, K[A:], V[A:], x=x, chi_cur=chi, K_A_for_rho=K[:A])
            if c.G0:
                rel = float(np.linalg.norm(c.z - y) / np.linalg.norm(y))
                if rel > c.B0 + 1e-11:
                    viol += 1
                certs.append(c.B0)
                rels.append(rel)
                rhos.append(c.rho_star)
        b0_rows.append({
            "drift_norm": radius, "certified_frac": len(certs) / 50.0,
            "violations": viol, "median_rel_err": float(np.median(rels)) if rels else None,
            "median_B0": float(np.median(certs)) if certs else None,
            "median_rho_star": float(np.median(rhos)) if rhos else None,
        })
    out["b0_taylor"] = b0_rows

    # 2. B_8 INT8 Certificate soundness & tightness
    K8_mat = rng.normal(0.0, 0.7, size=(2048, 64))
    V8_mat = rng.normal(0.0, 0.35, size=(2048, 64)) + 0.5
    Q_s = rng.normal(0.0, 0.5, size=(256, 64))
    sk_full = fit_whitened_svd(K8_mat, Q_sample=Q_s, r=64)
    b8_certs, b8_rels, b8_viol = [], [], 0
    for _ in range(100):
        x = rng.normal(0.0, 0.6, size=(64,))
        y = exact_attention(K8_mat, V8_mat, x)
        _, st = score_sketch(sk_full, x)
        R_idx = np.sort(np.unique(np.concatenate([np.arange(1920, 2048), np.argsort(-st[:1920])[:256]])))
        mask = np.zeros(2048, dtype=bool); mask[R_idx] = True
        T_idx = np.flatnonzero(~mask)
        e8 = float(np.max(np.abs(st[T_idx] - K8_mat[T_idx] @ x))) + 1e-12
        c = certify_b8(K8_mat[R_idx], V8_mat[R_idx], V8_mat[T_idx], x, st[T_idx], e8)
        if c.G8:
            rel = float(np.linalg.norm(c.z - y) / np.linalg.norm(y))
            if rel > c.B8 + 1e-11:
                b8_viol += 1
            b8_certs.append(c.B8); b8_rels.append(rel)
    out["b8_int8"] = {
        "trials": 100, "certified_frac": len(b8_certs) / 100.0, "violations": b8_viol,
        "median_rel_err": float(np.median(b8_rels)), "median_B8": float(np.median(b8_certs)),
    }

    # 3. Online Conformal Auditor over T=4000 drifting steps
    aud = ConformalAuditor(p_aud=1.0 / 8.0, alpha_star=0.1, gamma=0.04, seed=2026)
    for t in range(4000):
        drift = 0.05 * math.sin(2.0 * math.pi * t / 800.0)
        p_miss = float(np.clip(aud.alpha + drift, 0.0, 1.0))
        aud.step(miss=bool(rng.random() < p_miss))
    out["conformal_auditor"] = {
        "T": aud.t, "p_aud": aud.p_aud, "alpha_star": aud.alpha_star, "gamma": aud.gamma,
        "audits_run": aud.audit_count, "empirical_miss_rate": aud.empirical_miss_rate,
        "abs_err": abs(aud.empirical_miss_rate - aud.alpha_star),
        "hoeffding_aci_bound_delta05": aud.deviation_bound(delta=0.05),
        "within_bound": abs(aud.empirical_miss_rate - aud.alpha_star) <= aud.deviation_bound(delta=0.05),
    }

    with open("results/v3_certificates_and_auditor.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
