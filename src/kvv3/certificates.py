"""Deterministic Certificates B_0(z) (Taylor Anchor) and B_8(z) (INT8 Sketch),
Content Hash chi, Multi-Head Output Projection Bound, and Byte-Read Accounting.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import numpy as np


def beta_fn(b: float | np.ndarray) -> float | np.ndarray:
    arr = np.asarray(b, dtype=np.float64)
    scalar = arr.ndim == 0
    arr = np.atleast_1d(arr)
    out = np.empty_like(arr)
    small = np.abs(arr) < 1e-5
    if np.any(small):
        bs = arr[small]
        out[small] = 0.5 + bs / 6.0 + (bs ** 2) / 24.0 + (bs ** 3) / 120.0 + (bs ** 4) / 720.0
    if np.any(~small):
        bl = arr[~small]
        out[~small] = np.expm1(bl) / (bl * bl) - 1.0 / bl
    return float(out[0]) if scalar else out


def content_hash(K: np.ndarray, V: np.ndarray, header: bytes = b"KVV3\x00") -> bytes:
    h = hashlib.sha256()
    h.update(header)
    h.update(np.ascontiguousarray(K).tobytes())
    h.update(np.ascontiguousarray(V).tobytes())
    return h.digest()


@dataclass(frozen=True)
class TaylorRecord:
    a: np.ndarray
    c: np.ndarray
    ell: float
    mu_0: float
    mu_1: np.ndarray
    m: np.ndarray
    U: np.ndarray
    e_Sigma: float
    Lambda: np.ndarray
    Gamma: np.ndarray
    e_J: float
    r_K: float
    v_star: float
    r0: int
    chi_rec: bytes


@dataclass(frozen=True)
class B0Certificate:
    z: np.ndarray
    B0: float
    G0: bool
    chi_match: bool
    D_tilde: float
    N_tilde_norm: float
    R_plus: float
    E_D: float
    E: float
    b_plus: float
    rho_star: float | None


@dataclass(frozen=True)
class B8Certificate:
    z: np.ndarray
    B8: float
    G8: bool
    chi_match: bool
    D_tilde: float
    N_tilde_norm: float
    L_8: float
    U_8: float
    m_8: float
    h_8: float
    V_8_plus: float
    E_D: float
    E: float


def build_taylor_record(
    K_A: np.ndarray,
    V_A: np.ndarray,
    a: np.ndarray,
    c: np.ndarray | None = None,
    r0: int = 16,
    K_full_for_hash: np.ndarray | None = None,
    V_full_for_hash: np.ndarray | None = None,
) -> TaylorRecord:
    K = np.asarray(K_A, dtype=np.float64)
    V = np.asarray(V_A, dtype=np.float64)
    a64 = np.asarray(a, dtype=np.float64)
    _, d = K.shape
    r0_eff = min(r0, d)

    ak = K @ a64
    ell = float(np.max(ak))
    w_a = np.exp(ak - ell)
    mu_0 = float(np.sum(w_a))

    if c is None:
        c64 = (w_a @ K) / mu_0
    else:
        c64 = np.asarray(c, dtype=np.float64)

    F = K - c64[None, :]
    mu_1 = w_a @ F
    m = w_a @ V

    Sigma = (F * w_a[:, None]).T @ F
    Sigma = 0.5 * (Sigma + Sigma.T)
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    U = eigvecs[:, :r0_eff] * np.sqrt(eigvals[:r0_eff])[None, :]
    e_Sigma = float(eigvals[r0_eff]) if r0_eff < d else 0.0
    e_Sigma = max(e_Sigma, float(np.linalg.norm(Sigma - U @ U.T, ord=2)))

    J = (V * w_a[:, None]).T @ F
    Uj, Sj, Vjt = np.linalg.svd(J, full_matrices=False)
    Lambda = Uj[:, :r0_eff] * Sj[:r0_eff][None, :]
    Gamma = Vjt[:r0_eff, :].T
    e_J = float(Sj[r0_eff]) if r0_eff < len(Sj) else 0.0
    e_J = max(e_J, float(np.linalg.norm(J - Lambda @ Gamma.T, ord=2)))

    r_K = float(np.max(np.linalg.norm(F, axis=1)))
    v_star = float(np.max(np.linalg.norm(V, axis=1)))

    Kh = K if K_full_for_hash is None else K_full_for_hash
    Vh = V if V_full_for_hash is None else V_full_for_hash
    chi = content_hash(Kh, Vh)

    return TaylorRecord(
        a=a64, c=c64, ell=ell, mu_0=mu_0, mu_1=mu_1, m=m,
        U=U, e_Sigma=e_Sigma, Lambda=Lambda, Gamma=Gamma, e_J=e_J,
        r_K=r_K, v_star=v_star, r0=r0_eff, chi_rec=chi,
    )


def certify_b0(
    rec: TaylorRecord,
    K_H: np.ndarray,
    V_H: np.ndarray,
    x: np.ndarray,
    z: np.ndarray | None = None,
    chi_cur: bytes | None = None,
    E_D: float = 1e-12,
    E_extra: float = 1e-12,
    K_A_for_rho: np.ndarray | None = None,
) -> B0Certificate:
    x64 = np.asarray(x, dtype=np.float64)
    u = x64 - rec.a
    u_norm = float(np.linalg.norm(u))
    u_norm_sq = float(np.dot(u, u))

    KH = np.asarray(K_H, dtype=np.float64)
    VH = np.asarray(V_H, dtype=np.float64)

    logits_H = KH @ x64 if KH.shape[0] > 0 else np.array([-np.inf])
    s = float(max(np.max(logits_H), rec.ell + float(np.dot(u, rec.c))))

    if KH.shape[0] > 0:
        w_H = np.exp(logits_H - s)
        Z_H_s = float(np.sum(w_H))
        N_H_s = w_H @ VH
    else:
        Z_H_s = 0.0
        N_H_s = np.zeros_like(rec.m)

    lam = float(np.exp(rec.ell + float(np.dot(u, rec.c)) - s))
    b_plus = u_norm * rec.r_K

    D_tilde = Z_H_s + lam * (rec.mu_0 + float(np.dot(rec.mu_1, u)))
    N_tilde = N_H_s + lam * (rec.m + rec.Lambda @ (rec.Gamma.T @ u))

    Ut_u = rec.U.T @ u
    R_plus = lam * float(beta_fn(b_plus)) * (float(np.dot(Ut_u, Ut_u)) + rec.e_Sigma * u_norm_sq)
    E = lam * rec.e_J * u_norm + E_extra

    if z is None:
        z_eval = (N_tilde / D_tilde) if abs(D_tilde) > 1e-30 else np.zeros_like(N_tilde)
    else:
        z_eval = np.asarray(z, dtype=np.float64)

    N_tilde_norm = float(np.linalg.norm(N_tilde))
    z_norm = float(np.linalg.norm(z_eval))
    G0 = (D_tilde > E_D) and (N_tilde_norm > E + rec.v_star * R_plus)

    if G0:
        num = (
            float(np.linalg.norm(N_tilde - D_tilde * z_eval))
            + E
            + E_D * z_norm
            + R_plus * (rec.v_star + z_norm)
        )
        den = N_tilde_norm - E - rec.v_star * R_plus
        B0 = num / den
    else:
        B0 = float("inf")

    chi_match = True if chi_cur is None else (chi_cur == rec.chi_rec)

    rho_star = None
    if K_A_for_rho is not None:
        KA = np.asarray(K_A_for_rho, dtype=np.float64)
        la = KA @ rec.a
        lx = KA @ x64
        pa = np.exp(la - np.max(la))
        pa /= np.sum(pa)
        px = np.exp(lx - np.max(lx))
        px /= np.sum(px)
        kl = float(np.sum(pa * (np.log(np.maximum(pa, 1e-300)) - np.log(np.maximum(px, 1e-300)))))
        rho_star = float(np.expm1(kl))

    return B0Certificate(
        z=z_eval, B0=B0, G0=G0, chi_match=chi_match,
        D_tilde=D_tilde, N_tilde_norm=N_tilde_norm, R_plus=R_plus,
        E_D=E_D, E=E, b_plus=b_plus, rho_star=rho_star,
    )


def certify_b8(
    K_R: np.ndarray,
    V_R: np.ndarray,
    V_T: np.ndarray,
    x: np.ndarray,
    s_tilde_T: np.ndarray,
    e_8: float,
    z: np.ndarray | None = None,
    c_v: np.ndarray | None = None,
    d_i_plus: np.ndarray | None = None,
    E_D: float = 1e-12,
    E: float = 1e-12,
    chi_cur: bytes | None = None,
    chi_rec: bytes | None = None,
) -> B8Certificate:
    KR = np.asarray(K_R, dtype=np.float64)
    VR = np.asarray(V_R, dtype=np.float64)
    VT = np.asarray(V_T, dtype=np.float64)
    x64 = np.asarray(x, dtype=np.float64)
    sT = np.asarray(s_tilde_T, dtype=np.float64)

    if c_v is None:
        c_v_arr = VT.mean(axis=0) if VT.shape[0] > 0 else np.zeros(VR.shape[1], dtype=np.float64)
    else:
        c_v_arr = np.asarray(c_v, dtype=np.float64)

    if d_i_plus is None:
        d_plus = np.linalg.norm(VT - c_v_arr[None, :], axis=1) if VT.shape[0] > 0 else np.zeros(0)
    else:
        d_plus = np.asarray(d_i_plus, dtype=np.float64)

    logits_R = KR @ x64
    max_R = float(np.max(logits_R)) if logits_R.size > 0 else -np.inf
    max_T = float(np.max(sT)) + e_8 if sT.size > 0 else -np.inf
    s = max(max_R, max_T)

    w_R = np.exp(logits_R - s)
    Z_R_s = float(np.sum(w_R))
    N_R_s = w_R @ VR

    if sT.size > 0:
        exp_sT = np.exp(sT - s)
        sum_exp_sT = float(np.sum(exp_sT))
        L_8 = sum_exp_sT * float(np.exp(-e_8))
        U_8 = sum_exp_sT * float(np.exp(e_8))
        V_8_plus = float(np.exp(e_8)) * float(np.dot(exp_sT, d_plus))
    else:
        L_8 = U_8 = V_8_plus = 0.0

    m_8 = 0.5 * (U_8 + L_8)
    h_8 = 0.5 * (U_8 - L_8)

    D_tilde = Z_R_s + m_8
    N_tilde = N_R_s + m_8 * c_v_arr

    if z is None:
        z_eval = (N_tilde / D_tilde) if abs(D_tilde) > 1e-30 else np.zeros_like(N_tilde)
    else:
        z_eval = np.asarray(z, dtype=np.float64)

    N_tilde_norm = float(np.linalg.norm(N_tilde))
    c_v_norm = float(np.linalg.norm(c_v_arr))
    z_norm = float(np.linalg.norm(z_eval))

    G8 = (D_tilde > E_D + h_8) and (N_tilde_norm > E + V_8_plus + h_8 * c_v_norm)
    if G8:
        num = (
            float(np.linalg.norm(N_tilde - D_tilde * z_eval))
            + E
            + E_D * z_norm
            + V_8_plus
            + h_8 * float(np.linalg.norm(c_v_arr - z_eval))
        )
        den = N_tilde_norm - E - V_8_plus - h_8 * c_v_norm
        B8 = num / den
    else:
        B8 = float("inf")

    chi_match = True if (chi_cur is None or chi_rec is None) else (chi_cur == chi_rec)

    return B8Certificate(
        z=z_eval, B8=B8, G8=G8, chi_match=chi_match,
        D_tilde=D_tilde, N_tilde_norm=N_tilde_norm,
        L_8=L_8, U_8=U_8, m_8=m_8, h_8=h_8, V_8_plus=V_8_plus,
        E_D=E_D, E=E,
    )


def multihead_output_bound(
    W_heads: list[np.ndarray] | np.ndarray,
    z_heads: np.ndarray,
    eta_heads: np.ndarray,
) -> float:
    total = 0.0
    for W_h, z_h, eta_h in zip(W_heads, z_heads, eta_heads):
        if not (0.0 <= eta_h < 1.0):
            return float("inf")
        op_norm = float(np.linalg.norm(np.asarray(W_h, dtype=np.float64), ord=2))
        z_norm = float(np.linalg.norm(np.asarray(z_h, dtype=np.float64)))
        total += op_norm * (float(eta_h) / (1.0 - float(eta_h))) * z_norm
    return total


def byte_accounting(
    d: int,
    H_len: int,
    A: int,
    C_idx: int,
    N_rows: int,
    r0_per_head: list[int] | None = None,
    n_8: int = 0,
    flag_rd: int = 1,
    flag_ver: int = 0,
    flag_8: int = 0,
    I_aud: int = 0,
) -> dict[str, int]:
    recs = [8 * (4 * d + 3 * d * r0 + 9) + 33 for r0 in (r0_per_head or [])]
    aud_8 = A * (d + 4) + 28 * d + (4 * d + 4) * n_8 + 32
    B_read = (
        4 * d * H_len
        + flag_rd * (C_idx + (4 * d + 4) * N_rows)
        + 32 * flag_ver
        + sum(recs)
        + flag_8 * aud_8
        + 4 * d * A * I_aud
    )
    return {
        "rec_0_total": sum(recs),
        "aud_8": aud_8,
        "B_read": B_read,
        "dense_bytes": 4 * d * (H_len + A),
    }
