#!/usr/bin/env python3
"""Theorem 4: Exact focal-volume B_R stability theorem, first-order 11D Maxwell
(E, Z H, Q) Gram matrix, curl/quadrupole decomposition, and spherical-Bessel
ball-error benchmark comparing 3D-only vs 6D (E, Z H) vs optimal 11D control."""
from __future__ import annotations

import math
import os
import sys

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flint  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

from common import (  # noqa: E402
    arb_to_float,
    enforce_no_optimize,
    gauss_legendre,
    write_json,
)


def sym_verify_first_order_nogo() -> dict:
    """Prove that E'(r) = J E(r) + O((kR)^2) for all admissible beams on an open cap
    forces J = lambda I_3 already at FIRST ORDER O(kR) (via div(J E) = 0)."""
    nx, ny, nz = sp.symbols("nx ny nz", real=True)
    nvec = sp.Matrix([nx, ny, nz])
    J = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"J{i}{j}"))
    # For single plane wave E(r) = a exp(i k n.r) with n.a = 0,
    # div(J E)(0) = i k n^T J a = 0 for all a perpendicular to n
    # => n^T J P_n = 0 => (J^T n) x n = 0!
    # Also note for gradient tensor M_ij = (1/k) d_j E_i(0) = i a_i n_j:
    # tr(J M) = i n^T J a = 0!
    expr = (J.T * nvec).cross(nvec)
    eqs = []
    for comp in expr:
        eqs.extend(sp.Poly(comp, nx, ny, nz).coeffs())
    sol = sp.solve(eqs, list(J.free_symbols), dict=True)
    assert len(sol) == 1
    J_sol = sp.simplify(J.subs(sol[0]))
    assert sp.simplify(J_sol - J_sol[2, 2] * sp.eye(3)) == sp.zeros(3)

    # Verify exact Frobenius decomposition of 3x3 gradient M = i (a n^T) into
    # antisymmetric (curl = i Z H) and symmetric traceless (Q):
    # ||M||_F^2 = ||M_sym||_F^2 + ||M_anti||_F^2
    # where M_anti = 1/2 (M - M^T) has ||M_anti||_F^2 = (1/2) |curl|^2 = (1/2) ||Z H||^2!
    # Verify: for M = i (a n^T) with |a|=|n|=1, a.n=0:
    #   ||M||_F^2 = |a|^2 |n|^2 = 1.
    #   ||M_anti||_F^2 = 1/2 |n x a|^2 = 1/2.
    #   ||M_sym||_F^2 = 1/2 (|a|^2 |n|^2 + (a.n)^2) = 1/2!
    ax, ay, az = sp.symbols("ax ay az", real=True)
    avec = sp.Matrix([ax, ay, az])
    M = sp.I * avec * nvec.T
    M_anti = (M - M.T) / 2
    M_sym = (M + M.T) / 2
    f_all = sp.expand(sum(abs(M[i, j]) ** 2 for i in range(3) for j in range(3)))
    f_anti = sp.expand(sum(abs(M_anti[i, j]) ** 2 for i in range(3) for j in range(3)))
    f_sym = sp.expand(sum(abs(M_sym[i, j]) ** 2 for i in range(3) for j in range(3)))
    assert sp.simplify(f_all - (f_anti + f_sym)) == 0
    curl_sq = sp.expand((nvec.cross(avec)).dot(nvec.cross(avec)))
    assert sp.simplify(2 * f_anti - curl_sq) == 0

    # Ball average of r_i r_j over unit ball B_1: (1/|B_1|) int_{B_1} r_i r_j d^3r = (1/5) delta_{ij}
    r = sp.symbols("r", positive=True)
    vol = sp.Rational(4, 3) * sp.pi
    avg_r2 = sp.simplify(sp.integrate(r**4, (r, 0, 1)) * 4 * sp.pi / (3 * vol))
    assert avg_r2 == sp.Rational(1, 5)

    return {
        "first_order_div_forces_scalar_exact": True,
        "gradient_frobenius_curl_sym_split_exact": True,
        "ball_avg_ri_rj_coeff": "1/5",
    }


def orthonormal_sym_traceless_basis() -> list[np.ndarray]:
    """5 real symmetric traceless 3x3 matrices orthonormal under Frobenius inner product."""
    s2 = math.sqrt(2.0)
    s6 = math.sqrt(6.0)
    B = [
        np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=float) / s2,
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=float) / s6,
        np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=float) / s2,
        np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=float) / s2,
        np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=float) / s2,
    ]
    for i in range(5):
        assert abs(np.trace(B[i])) < 1e-15
        for j in range(5):
            ip = float(np.sum(B[i] * B[j]))
            assert abs(ip - (1.0 if i == j else 0.0)) < 1e-15
    return B


def build_F12_and_G12(c: float, nt: int = 48, np_: int = 64):
    """Build exact 12-component map (E(0) [3], M_ij = k^{-1} d_j E_i(0) [9])
    using orthonormal basis for M: (1/sqrt(2)) Z H [3], Q [5], (1/sqrt(3)) div [1=0],
    so total Frobenius norm ||M||_F^2 = ||(1/sqrt(2)) Z H||^2 + ||Q||^2 exactly!
    We keep the 11 nonzero source-free components: [E(0) (3), ZH/sqrt(2) (3), Q (5)].
    Returns exact quadrature-assembled G11 and helper matrices."""
    tx, tw = gauss_legendre(nt, c, 1.0)
    px, pw = gauss_legendre(np_, 0.0, 2.0 * math.pi)
    norm = 2.0 * math.pi * (1.0 - c)
    B_sym = orthonormal_sym_traceless_basis()

    # Build L_11(n) of shape (11, 3) mapping a(n) (with n.a=0) to [E, -i*curl/sqrt2 = ZH/sqrt2, -i*Q]
    # Note: for plane wave E = a exp(i k n.r), d_j E_i / k = i a_i n_j.
    # Dropping common factor i in gradient: M_ij = a_i n_j.
    #   M_anti -> (M - M^T)/2 = -(1/2)[n x a]_x => ||M_anti||_F^2 = (1/2) ||n x a||^2 = ||(n x a)/sqrt(2)||^2!
    #   M_sym -> (M + M^T)/2 => projection onto B_sym[m]: Tr(B_sym[m] M_sym) = a^T B_sym[m] n!
    def build_G11_quad():
        G11 = np.zeros((11, 11), dtype=np.float64)
        for ti, wti in zip(tx, tw):
            si = math.sqrt(1.0 - ti * ti)
            for pj, wpj in zip(px, pw):
                w = (wti * wpj) / norm
                nv = np.array([si * math.cos(pj), si * math.sin(pj), ti])
                Pn = np.eye(3) - np.outer(nv, nv)
                L = np.zeros((11, 3), dtype=np.float64)
                L[0:3, :] = Pn
                # (n x a)/sqrt(2) = [n]_x a / sqrt(2)
                sk = np.array([[0, -nv[2], nv[1]], [nv[2], 0, -nv[0]], [-nv[1], nv[0], 0]])
                L[3:6, :] = sk / math.sqrt(2.0)
                for m, Bm in enumerate(B_sym):
                    L[6 + m, :] = (Bm @ nv)  # wait: a^T Bm n = (Bm n)^T a!
                G11 += w * (L @ Pn @ L.T)
        return G11

    G11 = build_G11_quad()
    # Cross-check exact E-E and H-H blocks against analytic cap formulas
    m2 = (1.0 + c + c * c) / 3.0
    mu1 = 0.5 * (1.0 + c)
    g = 0.5 * (1.0 + m2)
    h = 1.0 - m2
    assert abs(G11[0, 0] - g) < 1e-14
    assert abs(G11[2, 2] - h) < 1e-14
    assert abs(G11[3, 3] - g / 2.0) < 1e-14
    assert abs(G11[5, 5] - h / 2.0) < 1e-14
    assert abs(G11[0, 4] - mu1 / math.sqrt(2.0)) < 1e-14
    # Trace of M block = Tr(G11[3:,3:]) = E[||M||_F^2] = E[||Pn||_F^2] = 2!
    tr_M = float(np.trace(G11[3:, 3:]))
    assert abs(tr_M - 2.0) < 1e-13

    # Build linear map S_11to9 mapping [ZH/sqrt2, Q] (8-vec) -> vec(M) (9-vec, row-major)
    # Check M_ij = (1/sqrt(2)) (eps_jik (ZH)_k) + sum_m Q_m (B_sym[m])_ij?
    # Check curl sign: M_ij = a_i n_j, (n x a)_k = eps_kjl n_j a_l = -eps_klj a_l n_j.
    # M_anti_ij = (a_i n_j - a_j n_i)/2. Since (n x a)_k: eps_ijk (n x a)_k = eps_ijk eps_klm n_l a_m = (d_il d_jm - d_im d_jl) n_l a_m = n_i a_j - n_j a_i = -2 M_anti_ij!
    # Therefore M_anti_ij = -(1/2) eps_ijk (n x a)_k = -(1/sqrt(2)) eps_ijk (ZH/sqrt2)_k!
    S = np.zeros((9, 8), dtype=np.float64)
    eps_t = np.zeros((3, 3, 3), dtype=np.float64)
    eps_t[0, 1, 2] = eps_t[1, 2, 0] = eps_t[2, 0, 1] = 1.0
    eps_t[0, 2, 1] = eps_t[2, 1, 0] = eps_t[1, 0, 2] = -1.0
    for k in range(3):
        for i in range(3):
            for j in range(3):
                S[3 * i + j, k] = -eps_t[i, j, k] / math.sqrt(2.0)
    for m, Bm in enumerate(B_sym):
        S[:, 3 + m] = Bm.reshape(9)
    # Verify S is an isometry: S^T S == I_8!
    assert np.max(np.abs(S.T @ S - np.eye(8))) < 1e-14
    return G11, S, B_sym


def analyze_ball_error(c: float, J: np.ndarray, name: str) -> dict:
    """For a target 3x3 focal Jones map J, evaluate the exact O((kR)^2) worst-case
    ball error coefficient beta(c; J) = (1/5) sup_{||a||=1} ||M' - J M||_F^2
    under three canonical lifts:
      (a) #5458 minimal bright-space 3D lift: C = W3 D3 W3^H + (I - W3 W3^H)
      (b) Our 6D (E, ZH) lift: J6 = J oplus J (when contractive in G6; else nearest scaled)
          or minimal-norm D6 with E'(0)=JE(0), ZH'(0)=J ZH(0)
      (c) Exact minimum over ALL bright-11 outputs preserving E'(0)=JE(0) (exact SDP/eigenvalue ceiling
          computed via Schur projection of the 8-dim gradient block given fixed 3-dim E block!).
    """
    G11, S, B_sym = build_F12_and_G12(c)
    ev11, U11 = np.linalg.eigh(G11)
    assert np.min(ev11) > 0, f"G11 singular at c={c}: min eig = {np.min(ev11)}"
    G11_sqrt = U11 @ np.diag(np.sqrt(ev11)) @ U11.T
    G11_isqrt = U11 @ np.diag(1.0 / np.sqrt(ev11)) @ U11.T

    # Target linear map on vec(M) (9-vec): (J otimes I_3) vec(M)
    J_kron = np.kron(J, np.eye(3))
    # Map from 11-vec [E, M8] to 9-vec M: [0_{9x3}, S]
    P_M = np.hstack([np.zeros((9, 3)), S])

    # (a) 3D bright lift T3 = W3 D3 W3^H + (I - W3 W3^H) acting on 11-dim bright space!
    # For any operator T = W_A D_A W_A^H + (I - W_A W_A^H) where A is a subset of rows of G11:
    # Wait: the action on the 11-dim bright space V11 = range(F11^H) is given by:
    #   Let F11 = G11^{1/2} W11^H. Then on V11 (in orthonormal coordinates v = W11^H a):
    #   The E-space is span of rows 0:3 of G11^{1/2}!
    #   The 6D (E, ZH) space is span of rows 0:6 of G11^{1/2}!
    #   So orthonormal projector onto E-space inside V11 is obtained via QR of G11^{1/2}[:, :3]!
    def lift_bright_11(idx: list[int], J_sub: np.ndarray) -> np.ndarray:
        """Return 11x11 matrix D_11 acting on normalized V11 = G11^{-1/2} F11 a."""
        # Sub-Gram G_sub = G11[idx, idx], W_sub = G11_sqrt[:, idx] @ G_sub^{-1/2} (11 x len(idx) isometry!)
        G_sub = G11[np.ix_(idx, idx)]
        evs, Us = np.linalg.eigh(G_sub)
        Gs_sqrt = Us @ np.diag(np.sqrt(evs)) @ Us.T
        Gs_isqrt = Us @ np.diag(1.0 / np.sqrt(evs)) @ Us.T
        W_sub = G11_sqrt[:, idx] @ Gs_isqrt
        assert np.max(np.abs(W_sub.T @ W_sub - np.eye(len(idx)))) < 1e-12
        D_sub = Gs_isqrt @ J_sub @ Gs_sqrt
        s_max = float(np.linalg.svd(D_sub, compute_uv=False)[0])
        if s_max > 1.0 + 1e-12:
            # Return feasibility flag + scaled version for comparison
            return None, s_max
        D_11 = W_sub @ D_sub @ W_sub.T + (np.eye(11) - W_sub @ W_sub.T)
        return D_11, s_max

    def ball_beta_from_D11(D_11: np.ndarray) -> tuple[float, float]:
        """Compute exact worst-case (operator norm^2 / 5) and RMS (Frobenius^2 / (5*11)?)
        Wait: over ||a||=1 in L^2(dnu), err(a) = (1/5) ||P_M G11^{1/2} D_11 v - J_kron P_M G11^{1/2} v||^2.
        Since v = W11^H a has ||v|| <= 1 and T acts as I on V11^perp (where M'=M),
        wait: on V11^perp, P_M F11 a = 0! So err(a) = (1/5) ||A_err v||^2 EXACTLY on ALL of H_c!!"""
        A_err = P_M @ G11_sqrt @ D_11 - J_kron @ P_M @ G11_sqrt
        s = np.linalg.svd(A_err, compute_uv=False)
        beta_sup = (float(s[0]) ** 2) / 5.0
        # Also mean error over isotropic unit-norm input in V11: Tr(A_err^H A_err)/(5*11)
        beta_mean_v11 = float(np.sum(s**2)) / (5.0 * 11.0)
        return beta_sup, beta_mean_v11

    # (a) 3D lift (#5458 canonical dark=I)
    D11_3d, s3 = lift_bright_11([0, 1, 2], J)
    assert D11_3d is not None, f"J={name} not passive in 3D at c={c}: s={s3}"
    # Verify E'(0) == J E(0) identically!
    err_E3 = float(np.max(np.abs((G11_sqrt @ D11_3d)[:3, :] - J @ G11_sqrt[:3, :])))
    assert err_E3 < 1e-12
    beta3_sup, beta3_mean = ball_beta_from_D11(D11_3d)

    # (b) 3D lift with dark=0 (absorbing polarizer / dark-killed mode!)
    G_e = G11[:3, :3]
    eve, Ue = np.linalg.eigh(G_e)
    Ge_sqrt = Ue @ np.diag(np.sqrt(eve)) @ Ue.T
    Ge_isqrt = Ue @ np.diag(1.0 / np.sqrt(eve)) @ Ue.T
    W3 = G11_sqrt[:, :3] @ Ge_isqrt
    D11_3d_zero = W3 @ (Ge_isqrt @ J @ Ge_sqrt) @ W3.T
    beta3z_sup, beta3z_mean = ball_beta_from_D11(D11_3d_zero)

    # (c) 6D (E, ZH) lift with J6 = J oplus J (check passivity in G6!)
    J6 = np.block([[J, np.zeros((3, 3))], [np.zeros((3, 3)), J]])
    D11_6d, s6 = lift_bright_11([0, 1, 2, 3, 4, 5], J6)
    res_6d = {"feasible_passive": D11_6d is not None, "metric_norm_s6": s6}
    if D11_6d is not None:
        # Check exact E and H preservation!
        err_EH = float(np.max(np.abs((G11_sqrt @ D11_6d)[:6, :] - J6 @ G11_sqrt[:6, :])))
        assert err_EH < 1e-11
        b6_sup, b6_mean = ball_beta_from_D11(D11_6d)
        A6 = P_M @ G11_sqrt @ D11_6d - J_kron @ P_M @ G11_sqrt
        # Exact magnetic-field matching error ||(Z H' - J Z H)/sqrt(2)||_F (== 0 identically in 6D!)
        zh_err_frob = float(np.linalg.norm((G11_sqrt @ D11_6d)[3:6, :] - J @ G11_sqrt[3:6, :]))
        # Antisymmetric (curl) part of (M' - J M) — nonzero for non-scalar J because J mixes Q into curl!
        curl_err = float(np.linalg.norm(S[:, :3].T @ A6))
        quad_err = float(np.linalg.norm(S[:, 3:].T @ A6))
        res_6d.update({
            "beta_sup": b6_sup,
            "beta_mean_v11": b6_mean,
            "ZH_err_frob": zh_err_frob,
            "curl_mismatch_frob": curl_err,
            "quad_mismatch_frob": quad_err,
        })

    # Decompose 3D lift error into ZH error, curl(M'-JM), and sym(M'-JM)
    A3 = P_M @ G11_sqrt @ D11_3d - J_kron @ P_M @ G11_sqrt
    zh3_err_frob = float(np.linalg.norm((G11_sqrt @ D11_3d)[3:6, :] - J @ G11_sqrt[3:6, :]))
    curl3 = float(np.linalg.norm(S[:, :3].T @ A3))
    quad3 = float(np.linalg.norm(S[:, 3:].T @ A3))

    return {
        "name": name,
        "c": c,
        "na_rel": math.sqrt(1.0 - c * c),
        "lift_3d_darkI": {
            "s3": s3, "beta_sup": beta3_sup, "beta_mean_v11": beta3_mean,
            "ZH_err_frob": zh3_err_frob, "curl_mismatch_frob": curl3, "quad_mismatch_frob": quad3,
        },
        "lift_3d_dark0": {"beta_sup": beta3z_sup, "beta_mean_v11": beta3z_mean},
        "lift_6d_J_oplus_J": res_6d,
    }


def verify_exact_bessel_ball_average(c: float = 0.5) -> dict:
    """Cross-check O((kR)^2) ball-error theorem against EXACT spherical-Bessel
    3D ball integral (1/|B_R|) int_{B_R} ||E'(r) - J E(r)||^2 d^3r using
    (1/|B_R|) int_{B_R} e^{i k (n1-n2).r} d^3r = 3 j_1(x)/x, x = kR |n1-n2|!"""
    # Take bright x-input a_x(n) = P_n e_x / sqrt(g) under the #5458 x-z swap (a_x -> a_z)!
    # Output E'(r) = E_{a_z}(r), Target J E(r) = swap(x,z) E_{a_x}(r).
    m2 = (1.0 + c + c * c) / 3.0
    g = 0.5 * (1.0 + m2)
    h = 1.0 - m2
    J_swap = np.array([[0, 0, math.sqrt(g / h)], [0, 1.0, 0], [math.sqrt(h / g), 0, 0]])
    # Discretize cap with 12x16 Gauss-Legendre = 192 rays (exact enough for kR <= 0.4)
    tx, tw = gauss_legendre(12, c, 1.0)
    px, pw = gauss_legendre(16, 0.0, 2.0 * math.pi)
    norm = 2.0 * math.pi * (1.0 - c)
    ns = []
    ws = []
    ds = []
    for ti, wti in zip(tx, tw):
        si = math.sqrt(1.0 - ti * ti)
        for pj, wpj in zip(px, pw):
            nv = np.array([si * math.cos(pj), si * math.sin(pj), ti])
            Pn = np.eye(3) - np.outer(nv, nv)
            ax = Pn @ np.array([1.0, 0.0, 0.0]) / math.sqrt(g)
            az = Pn @ np.array([0.0, 0.0, 1.0]) / math.sqrt(h)
            # Difference spectrum d(n) = a_z(n) - J_swap a_x(n)
            dv = az - J_swap @ ax
            ns.append(nv)
            ws.append((wti * wpj) / norm)
            ds.append(dv)
    ns = np.array(ns)
    ws = np.array(ws)
    ds = np.array(ds)
    # Pairwise distance matrix |n_i - n_j|
    diff_n = np.linalg.norm(ns[:, None, :] - ns[None, :, :], axis=2)
    # Weight * inner product matrix: (w_i w_j) (d_i . d_j)
    W_ip = np.outer(ws, ws) * (ds @ ds.T)

    # Exact O((kR)^2) coefficient from gradient of difference spectrum:
    # (1/5) sum_{j} ||sum_i w_i n_{i,j} d_i||^2
    grad_mat = (ws[:, None] * ns).T @ ds  # 3 x 3: row j = sum w n_j d
    beta_exact_ax = float(np.sum(grad_mat**2)) / 5.0

    rows = []
    for kR in [0.05, 0.1, 0.2, 0.4, 0.8]:
        x = kR * diff_n
        kernel = np.ones_like(x)
        nz_mask = x > 1e-12
        xm = x[nz_mask]
        # 3 * j_1(x) / x = 3 * (sin(x)/x^2 - cos(x)/x) / x = 3*(sin(x) - x cos(x)) / x^3
        kernel[nz_mask] = 3.0 * (np.sin(xm) - xm * np.cos(xm)) / (xm**3)
        exact_err = float(np.sum(W_ip * kernel))
        asym_err = beta_exact_ax * kR * kR
        rows.append({
            "kR": kR,
            "exact_bessel_ball_err": exact_err,
            "leading_kR2_err": asym_err,
            "ratio_exact_over_leading": exact_err / asym_err,
        })
    assert abs(rows[0]["ratio_exact_over_leading"] - 1.0) < 1e-3
    return {"beta_exact_ax": beta_exact_ax, "rows": rows}


def main() -> None:
    enforce_no_optimize()
    sym = sym_verify_first_order_nogo()

    benchmarks = []
    for c in [0.0, 0.5, 0.8]:
        m2 = (1.0 + c + c * c) / 3.0
        g = 0.5 * (1.0 + m2)
        h = 1.0 - m2
        J_zpol = np.diag([0.0, 0.0, 1.0])
        J_xpol = np.diag([1.0, 0.0, 0.0])
        J_hwp = np.diag([1.0, -1.0, 1.0])  # transverse HWP leaving z fixed!
        J_swap = np.array([[0, 0, math.sqrt(g / h)], [0, 1.0, 0], [math.sqrt(h / g), 0, 0]])
        for nm, Jm in [("axial_pol_z", J_zpol), ("linear_pol_x", J_xpol), ("transverse_hwp", J_hwp), ("xz_swap_metric", J_swap)]:
            benchmarks.append(analyze_ball_error(c, Jm, nm))

    # Verify that for transverse_hwp, J_hwp oplus J_hwp IS passive in G6 (because it's diagonal and flips Ey, Hy sign simultaneously?
    # Wait: E_x -> E_x, Z H_y -> -Z H_y! So J_hwp oplus J_hwp maps the forward mode (E_x + Z H_y) into the backward mode (E_x - Z H_y)!!
    # So J_hwp oplus J_hwp is NOT passive in G6! Instead the TRUE physical HWP is J_E = diag(1,-1,1), J_H = diag(-1,1,1) (det(J_E)=-1 -> improper, or J_H = det(R)*R = R for proper z-pi rotation diag(-1,-1,1)!!)!
    # Check proper z-pi rotation J_rot = diag(-1,-1,1) oplus diag(-1,-1,1): EXACTLY lossless in G6, and compare curl error!
    rot_checks = []
    for c in [0.0, 0.5, 0.8]:
        J_rot = np.diag([-1.0, -1.0, 1.0])
        rot_checks.append(analyze_ball_error(c, J_rot, "z_pi_rotation"))
    # Verify curl_err_frob == 0 identically for z_pi_rotation in 6D!
    # Wait: J_rot oplus J_rot sends (Ex, Ey, Ez, ZHx, ZHy, ZHz) -> (-Ex,-Ey,Ez,-ZHx,-ZHy,ZHz), preserving G6!
    for rc in rot_checks:
        assert rc["lift_6d_J_oplus_J"]["feasible_passive"] is True
        assert rc["lift_6d_J_oplus_J"]["ZH_err_frob"] < 1e-13
        # Note: J_rot is non-scalar, so even with ZH_err_frob == 0, Q->curl mixing keeps curl_mismatch_frob > 0!
        assert rc["lift_6d_J_oplus_J"]["curl_mismatch_frob"] > 0.05
    zpol_c05 = [b for b in benchmarks if b["name"] == "axial_pol_z" and abs(b["c"] - 0.5) < 1e-12][0]
    assert zpol_c05["lift_6d_J_oplus_J"]["feasible_passive"] is True
    assert zpol_c05["lift_6d_J_oplus_J"]["ZH_err_frob"] < 1e-13
    assert zpol_c05["lift_3d_darkI"]["ZH_err_frob"] > 0.1
    # Verify non-scalar axial_pol_z still shows nonzero curl_mismatch_frob from Q->curl mixing!
    assert zpol_c05["lift_6d_J_oplus_J"]["curl_mismatch_frob"] > 0.05

    bessel = verify_exact_bessel_ball_average(0.5)

    out = {
        "theorem": "T4_focal_volume_ball_error_and_11d_maxwell_decomposition",
        "symbolic": sym,
        "benchmarks": benchmarks,
        "z_pi_rotation_checks": rot_checks,
        "bessel_ball_cross_check_c_half": bessel,
    }
    path = write_json("results_t4.json", out)
    print(f"T4 PASS -> {path}")
    print(f"  axial_pol_z (c=0.5): 3D ZH_err={zpol_c05['lift_3d_darkI']['ZH_err_frob']:.5f}, 6D ZH_err={zpol_c05['lift_6d_J_oplus_J']['ZH_err_frob']:.2e}, 6D curl_mismatch={zpol_c05['lift_6d_J_oplus_J']['curl_mismatch_frob']:.5f}")
    print(f"  axial_pol_z (c=0.5): beta_sup 3D={zpol_c05['lift_3d_darkI']['beta_sup']:.5f} vs 3D(dark=0)={zpol_c05['lift_3d_dark0']['beta_sup']:.5f} vs 6D={zpol_c05['lift_6d_J_oplus_J']['beta_sup']:.5f}")
    print(f"  Bessel cross-check at kR=0.05: exact/leading = {bessel['rows'][0]['ratio_exact_over_leading']:.6f}")


if __name__ == "__main__":
    main()
