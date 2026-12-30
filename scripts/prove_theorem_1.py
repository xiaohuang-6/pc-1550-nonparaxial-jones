#!/usr/bin/env python3
"""Theorem 1: Exact k_perp-diagonal bidirectional Maxwell scattering calculus
and planar-element focal realizability bounds on the continuous forward cap.
"""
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
import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

from common import (  # noqa: E402
    arb_abs_upper,
    arb_to_float,
    cap_moments_arb,
    enforce_no_optimize,
    gauss_legendre,
    write_json,
)


def sym_verify_frames_and_nogo() -> dict:
    """Symbolic verification of orthonormal (s,p) frames, Poynting flux Jacobian,
    transversality of 3x3 global Jones embeddings, and scalar-only obstruction."""
    t, phi = sp.symbols("t phi", real=True, positive=True)
    s = sp.sqrt(1 - t**2)
    cp, sp_ = sp.cos(phi), sp.sin(phi)

    n_plus = sp.Matrix([s * cp, s * sp_, t])
    n_minus = sp.Matrix([s * cp, s * sp_, -t])
    e_s = sp.Matrix([-sp_, cp, 0])
    e_p_plus = sp.Matrix([-t * cp, -t * sp_, s])
    e_p_minus = sp.Matrix([t * cp, t * sp_, s])

    checks = {}
    for name, vec in [("n_plus", n_plus), ("n_minus", n_minus), ("e_s", e_s),
                      ("e_p_plus", e_p_plus), ("e_p_minus", e_p_minus)]:
        assert sp.simplify(vec.dot(vec) - 1) == 0, f"{name} not unit"
    assert sp.simplify(n_plus.dot(e_s)) == 0
    assert sp.simplify(n_plus.dot(e_p_plus)) == 0
    assert sp.simplify(e_s.dot(e_p_plus)) == 0
    assert sp.simplify(n_minus.dot(e_s)) == 0
    assert sp.simplify(n_minus.dot(e_p_minus)) == 0
    assert sp.simplify(e_s.dot(e_p_minus)) == 0
    assert sp.simplify(e_s.cross(e_p_plus) - n_plus) == sp.Matrix([0, 0, 0])
    assert sp.simplify(e_s.cross(e_p_minus) - n_minus) == sp.Matrix([0, 0, 0])
    checks["right_handed_sp_frames_exact"] = True

    # Completeness: B^+ B^{+T} = I - n^+ n^{+T} = P_{n^+}
    B_plus = sp.Matrix.hstack(e_s, e_p_plus)
    B_minus = sp.Matrix.hstack(e_s, e_p_minus)
    P_plus = sp.eye(3) - n_plus * n_plus.T
    P_minus = sp.eye(3) - n_minus * n_minus.T
    assert sp.simplify(B_plus * B_plus.T - P_plus) == sp.zeros(3)
    assert sp.simplify(B_minus * B_minus.T - P_minus) == sp.zeros(3)
    checks["sp_completeness_exact"] = True

    # Arbitrary 2x2 T_sp, R_sp -> global 3x3 J_tr, J_ref satisfy exact transversality
    t11, t12, t21, t22 = sp.symbols("t11 t12 t21 t22")
    r11, r12, r21, r22 = sp.symbols("r11 r12 r21 r22")
    Tsp = sp.Matrix([[t11, t12], [t21, t22]])
    Rsp = sp.Matrix([[r11, r12], [r21, r22]])
    J_tr = B_plus * Tsp * B_plus.T
    J_ref = B_minus * Rsp * B_plus.T
    assert sp.simplify(n_plus.T * J_tr) == sp.zeros(1, 3)
    assert sp.simplify(J_tr * n_plus) == sp.zeros(3, 1)
    assert sp.simplify(n_minus.T * J_ref) == sp.zeros(1, 3)
    assert sp.simplify(J_ref * n_plus) == sp.zeros(3, 1)
    checks["global_3x3_transversality_exact"] = True

    # Meridional continuous frame removes phi-singularity at q=0
    qx, qy = sp.symbols("qx qy", real=True)
    tc = sp.sqrt(1 - qx**2 - qy**2)
    B_mer = sp.Matrix([
        [1 - qx**2 / (1 + tc), -qx * qy / (1 + tc)],
        [-qx * qy / (1 + tc), 1 - qy**2 / (1 + tc)],
        [-qx, -qy],
    ])
    nc = sp.Matrix([qx, qy, tc])
    assert sp.simplify(B_mer.T * nc) == sp.zeros(2, 1)
    assert sp.simplify(B_mer.T * B_mer - sp.eye(2)) == sp.zeros(2)
    # Expansion of B_mer at q=0: B_mer = [I_2; 0] - [0; q^T] + O(q^2)
    assert sp.simplify(B_mer.subs({qx: 0, qy: 0}) - sp.Matrix([[1, 0], [0, 1], [0, 0]])) == sp.zeros(3, 2)
    checks["meridional_frame_exact"] = True

    # Planar k_perp-diagonal focal obstruction: n^T J P_n == 0 for all n in open cap
    # <=> n^T J (I - n n^T) == 0 <=> J^T n parallel to n <=> (J^T n) x n == 0.
    nx, ny, nz = sp.symbols("nx ny nz", real=True)
    nvec = sp.Matrix([nx, ny, nz])
    J = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"J{i}{j}"))
    cross_expr = (J.T * nvec).cross(nvec)
    # Collect polynomial coefficients in (nx, ny, nz)
    eqs = []
    for comp in cross_expr:
        poly = sp.Poly(comp, nx, ny, nz)
        eqs.extend(poly.coeffs())
    sol = sp.solve(eqs, list(J.free_symbols), dict=True)
    assert len(sol) == 1
    J_sol = sp.simplify(J.subs(sol[0]))
    lam = J_sol[2, 2]
    assert sp.simplify(J_sol - lam * sp.eye(3)) == sp.zeros(3)
    checks["kperp_diagonal_focal_scalar_only_exact"] = True

    # Explicit non-factorization check for ideal p-polarizer (e_p e_p^T) and s-polarizer (e_s e_s^T)
    # Average over phi in [0, 2pi) of e_p e_p^T and e_s e_s^T
    P_p = e_p_plus * e_p_plus.T
    P_s = e_s * e_s.T
    avg_p = sp.simplify(sp.Matrix(3, 3, lambda i, j: sp.integrate(P_p[i, j], (phi, 0, 2 * sp.pi)) / (2 * sp.pi)))
    avg_s = sp.simplify(sp.Matrix(3, 3, lambda i, j: sp.integrate(P_s[i, j], (phi, 0, 2 * sp.pi)) / (2 * sp.pi)))
    assert sp.simplify(avg_p - sp.diag(t**2 / 2, t**2 / 2, 1 - t**2)) == sp.zeros(3)
    assert sp.simplify(avg_s - sp.diag(sp.Rational(1, 2), sp.Rational(1, 2), 0)) == sp.zeros(3)
    assert sp.simplify(avg_p + avg_s - sp.diag((1 + t**2) / 2, (1 + t**2) / 2, 1 - t**2)) == sp.zeros(3)

    # Integrate over t in [c, 1] normalized by (1-c)
    c = sp.symbols("c", real=True, positive=True)
    m2 = (1 + c + c**2) / 3
    g = (1 + m2) / 2
    h = 1 - m2
    Gp = sp.Matrix(3, 3, lambda i, j: sp.simplify(sp.integrate(avg_p[i, j], (t, c, 1)) / (1 - c)))
    Gs = sp.Matrix(3, 3, lambda i, j: sp.simplify(sp.integrate(avg_s[i, j], (t, c, 1)) / (1 - c)))
    G = sp.diag(g, g, h)
    # Action on bright modes a_i = P_n e_i / sqrt(G_ii) gives J_bright = G_elem * G^{-1}
    J_bright_p = sp.simplify(Gp * G.inv())
    J_bright_s = sp.simplify(Gs * G.inv())
    assert sp.simplify(J_bright_p - sp.diag(m2 / (1 + m2), m2 / (1 + m2), 1)) == sp.zeros(3)
    assert sp.simplify(J_bright_s - sp.diag(1 / (1 + m2), 1 / (1 + m2), 0)) == sp.zeros(3)
    assert sp.simplify(J_bright_p + J_bright_s - sp.eye(3)) == sp.zeros(3)
    checks["bright_p_s_polarizer_diagonal_exact"] = True

    # Contrast against uniform meridional x-input B_mer e_1 = (1-qx^2/(1+t), -qx qy/(1+t), -qx):
    # At phi, e_p . (B_mer e_1) = -t cos(phi) (1 - (1-t^2)cos^2/(1+t) ...) - sqrt(1-t^2)*(-sqrt(1-t^2)cos)
    # Actually simpler: write B_mer e_1 in polar coordinates (s cos phi, s sin phi, t):
    bm1 = sp.Matrix([
        1 - s**2 * cp**2 / (1 + t),
        -s**2 * cp * sp_ / (1 + t),
        -s * cp,
    ])
    # Compute focal E_x of bm1 and of P_p * bm1 (normalized by 1/(2pi(1-c)))
    in_ex = sp.simplify(sp.integrate(bm1[0], (phi, 0, 2 * sp.pi)) / (2 * sp.pi))
    out_p_ex = sp.simplify(sp.integrate((P_p * bm1)[0], (phi, 0, 2 * sp.pi)) / (2 * sp.pi))
    in_ex_cap = sp.simplify(sp.integrate(in_ex, (t, c, 1)) / (1 - c))
    out_p_ex_cap = sp.simplify(sp.integrate(out_p_ex, (t, c, 1)) / (1 - c))
    ratio_unif = sp.simplify(out_p_ex_cap / in_ex_cap)
    # Expected: in_ex = (1+t)/2 -> (3+c)/4 ; out_p_ex = t*(1+t)/2 -> integrate -> (1+c)/4 + ...
    ratio_bright = sp.simplify(m2 / (1 + m2))
    # Verify ratio_unif != ratio_bright identically (witness at c=1/2)
    diff_half = sp.simplify((ratio_unif - ratio_bright).subs(c, sp.Rational(1, 2)))
    assert diff_half != 0
    checks["non_factorization_p_polarizer_verified"] = True

    # Collimated limit of bright_p and bright_s: as c->1, m2->1 => both -> diag(1/2, 1/2, {1 or 0})
    assert sp.simplify(J_bright_p.subs(c, 1) - sp.diag(sp.Rational(1, 2), sp.Rational(1, 2), 1)) == sp.zeros(3)
    assert sp.simplify(J_bright_s.subs(c, 1) - sp.diag(sp.Rational(1, 2), sp.Rational(1, 2), 0)) == sp.zeros(3)

    # Exact focal amplitude ratio for uniform x-input under radial p-polarizer:
    # check ratio_unif simplified
    return {
        "checks": checks,
        "J_bright_p_formula": "diag(m/(1+m), m/(1+m), 1)",
        "J_bright_s_formula": "diag(1/(1+m), 1/(1+m), 0)",
        "uniform_x_in_cap": str(sp.factor(in_ex_cap)),
        "uniform_x_out_p_cap": str(sp.factor(out_p_ex_cap)),
        "uniform_x_p_ratio_formula": str(sp.simplify(ratio_unif)),
        "uniform_vs_bright_diff_c_half": str(diff_half),
        "uniform_vs_bright_diff_c_half_float": float(diff_half),
    }


def compute_diag_ceilings_arb() -> dict:
    """80-dps Arb evaluation of k_perp-diagonal conversion ceilings vs nonlocal #5458 bound."""
    c_values = ["0", "0.2", "0.5", "0.6", "0.8", "0.9", "0.95", "0.99"]
    rows = []
    # Also compute exact 2D quadrature of I_diag(c) = (1/sqrt(g)) * E_nu[ sqrt(1-t^2) * sqrt(1-(1-t^2)*cos^2 phi) ]
    # Notice phi-integral is (2/pi) * E(1-t^2), the complete elliptic integral of the second kind!
    # Check: integral_0^{2pi} sqrt(1 - s^2 cos^2 phi) dphi / (2pi) = (2/pi) * E(s^2)!
    # Because cos^2(phi) = sin^2(pi/2 - phi) -> standard parameter m = s^2 = 1-t^2.
    mp.mp.dps = 80
    for c_str in c_values:
        c_arb = flint.arb(c_str)
        c_mp = mp.mpf(c_str)
        na = arb_to_float((flint.arb(1) - c_arb**2).sqrt())
        mom = cap_moments_arb(c_arb)
        g = mom["g"]
        h = mom["h"]
        m2 = mom["m2"]
        # Exact optimal k_perp-diagonal amplitude |E_z'(0)| for bright x-input a_x
        def integrand(t):
            s2 = 1 - t * t
            return mp.sqrt(s2) * (2 / mp.pi) * mp.ellipe(s2)
        val_int = mp.quad(integrand, [c_mp, mp.mpf(1)]) / (1 - c_mp)
        eta_diag_opt = val_int / mp.sqrt(mp.mpf(str(arb_to_float(g))))
        # Cross-check g in mpmath exactly
        m2_mp = (1 + c_mp + c_mp**2) / 3
        g_mp = (1 + m2_mp) / 2
        h_mp = 1 - m2_mp
        eta_diag_opt = val_int / mp.sqrt(g_mp)
        sqrt_h = mp.sqrt(h_mp)
        ratio = eta_diag_opt / sqrt_h

        # Also compare with exact bright-x -> z integral using a fixed Cartesian x->z projection
        # P_n e_z e_x^T P_n gives ||...|| = s * sqrt(1 - s^2 cos^2 phi), same as saturated unitary rotator.
        # Compute bright-space p- and s-polarizer eigenvalues
        jp_perp = arb_to_float(m2 / (flint.arb(1) + m2))
        js_perp = arb_to_float(flint.arb(1) / (flint.arb(1) + m2))
        # Uniform x-input p-polarizer ratio: (c+1)*(c^2+2c+3)? let's evaluate numerically with mpmath
        in_unif = (3 + c_mp) / 4
        def out_p_int(t):
            # P_p * bm1 averaged over phi
            s2 = 1 - t * t
            # Use 32-pt exact formula: e_p = (-t cp, -t sp, s), bm1 = (1 - s^2 cp^2/(1+t), -s^2 cp sp, -s cp)
            # e_p . bm1 = -t cp + t s^2 cp/(1+t) - s^2 cp = -t cp + t(1-t)cp - (1-t^2)cp = (-t + t - t^2 - 1 + t^2)cp = -cp
            # Wait check: e_p . bm1 = (-t cp)(1 - s^2 cp^2/(1+t)) + (-t sp)(-s^2 cp sp) + s(-s cp)
            #   = -t cp + t s^2 cp (cp^2 + sp^2)/(1+t) - s^2 cp = -t cp + t(1-t) cp - (1-t^2) cp = -cp !!
            # Therefore (P_p bm1)_x = (-cp)*(-t cp) = t cp^2 -> phi-avg = t/2 !
            return t / 2
        out_unif = mp.quad(out_p_int, [c_mp, mp.mpf(1)]) / (1 - c_mp)
        unif_ratio = out_unif / in_unif

        rows.append({
            "c": float(c_str),
            "na_rel": na,
            "m2": arb_to_float(m2),
            "g": arb_to_float(g),
            "h": arb_to_float(h),
            "sqrt_h_nonlocal_cap": float(sqrt_h),
            "eta_diag_x_to_z_opt": float(eta_diag_opt),
            "diag_over_nonlocal_ratio": float(ratio),
            "diag_intensity_over_h": float(ratio**2),
            "J_bright_p_perp": jp_perp,
            "J_bright_s_perp": js_perp,
            "uniform_x_p_ratio": float(unif_ratio),
            "uniform_x_p_ratio_exact": float((1 + c_mp) / (3 + c_mp)),
            "uniform_ratio_check_err": float(abs(unif_ratio - (1 + c_mp) / (3 + c_mp))),
        })
        assert abs(unif_ratio - (1 + c_mp) / (3 + c_mp)) < mp.mpf("1e-70")
        assert float(ratio) < 1.0  # strictly below nonlocal #5458 ceiling for all c in [0, 1)

    # Also verify 2D numerical quadrature of eta_diag_x_to_z_opt at c=0.5 agrees with elliptic integral
    # Substitute t = cos(theta), dt = sin(theta) dtheta to remove the sqrt(1-t^2) endpoint singularity at t=1!
    thx, thw = gauss_legendre(64, 0.0, math.acos(0.5))
    px, pw = gauss_legendre(64, 0.0, 2.0 * math.pi)
    acc = 0.0
    for thi, wthi in zip(thx, thw):
        s = math.sin(thi)
        s2 = s * s
        inner = 0.0
        for pj, wpj in zip(px, pw):
            inner += wpj * math.sqrt(1.0 - s2 * math.cos(pj) ** 2)
        acc += wthi * (s * s) * inner  # s from sqrt(1-t^2), s from dt = sin(theta) dtheta
    acc /= (2.0 * math.pi * 0.5)
    m2_h = (1.0 + 0.5 + 0.25) / 3.0
    g_h = (1.0 + m2_h) / 2.0
    eta_2d = acc / math.sqrt(g_h)
    ref_row = [r for r in rows if abs(r["c"] - 0.5) < 1e-12][0]
    quad_err = abs(eta_2d - ref_row["eta_diag_x_to_z_opt"])
    assert quad_err < 1e-13

    # Verify exact k_perp-diagonal best approximation to ideal axial polarizer J_z = diag(0,0,1)
    # and ideal x-polarizer J_x = diag(1,0,0) in Hilbert-Schmidt focal residual ||F T - J F||_HS^2 / ||F||_HS^2
    # Wait: E_tr[ P_n J P_n ] vs J P_n: minimal pointwise error for each n is ||(I - P_n) J P_n||_F^2 = ||n^T J P_n||^2!
    hs_rows = []
    for c_str in ["0", "0.5", "0.8", "0.95"]:
        c_mp = mp.mpf(c_str)
        m2_mp = (1 + c_mp + c_mp**2) / 3
        m4_mp = (1 + c_mp + c_mp**2 + c_mp**3 + c_mp**4) / 5
        # Exact irreducible residual ||n^T J P_n||^2 integrated over cap:
        # For J = diag(0,0,1): n^T J P_n = n_z e_z^T (I - n n^T) -> norm^2 = n_z^2 (1 - n_z^2) = t^2 - t^4
        res_Jz = m2_mp - m4_mp
        # For J = diag(1,0,0): n^T J P_n = n_x e_x^T (I - n n^T) -> norm^2 = n_x^2 (1 - n_x^2)
        # phi-avg of n_x^2 = s^2/2, phi-avg of n_x^4 = 3 s^4 / 8
        # = (1 - t^2)/2 - 3(1-t^2)^2/8
        def jx_int(t):
            s2 = 1 - t * t
            return s2 / 2 - 3 * s2 * s2 / 8
        res_Jx = mp.quad(jx_int, [c_mp, mp.mpf(1)]) / (1 - c_mp)
        # For J = swap(x,z) = e_z e_x^T + e_x e_z^T + e_y e_y^T:
        # ||n^T J P_n||^2 = ||J^T n||^2 - (n^T J n)^2 = 1 - (2 n_x n_z)^2 = 1 - 4 n_x^2 n_z^2
        # phi-avg = 1 - 2 (1-t^2) t^2
        def jswap_int(t):
            return 1 - 2 * (1 - t * t) * t * t
        res_Jswap = mp.quad(jswap_int, [c_mp, mp.mpf(1)]) / (1 - c_mp)
        # Notice ||F||_HS^2 = Tr(G) = 2g + h = 2 exactly!
        hs_rows.append({
            "c": float(c_str),
            "na_rel": float(mp.sqrt(1 - c_mp * c_mp)),
            "irred_Jz_pointwise_ms": float(res_Jz),
            "irred_Jx_pointwise_ms": float(res_Jx),
            "irred_Jswap_pointwise_ms": float(res_Jswap),
            "res_Jz_exact_m2_minus_m4": float(m2_mp - m4_mp),
        })
    return {
        "cap_rows": rows,
        "quad_2d_cross_check_c_half": {"eta_2d": eta_2d, "elliptic_ref": ref_row["eta_diag_x_to_z_opt"], "abs_err": quad_err},
        "irreducible_pointwise_residuals": hs_rows,
        "collimated_limit_eta_diag_formula": "lim_{c->1} eta_diag_opt(c)/sqrt(h(c)) = 2*sqrt(2)/3 (intensity ratio 8/9)",
    }


def check_collimated_limit_ratio_exact() -> dict:
    """Exact c->1 limit of eta_diag_x_to_z_opt(c) / sqrt(h(c))."""
    # As c -> 1, let eps = 1 - c -> 0, t = 1 - u*eps, u in [0, 1].
    # s = sqrt(1-t^2) ~ sqrt(2*u*eps). (2/pi) E(s^2) -> 1. g -> 1.
    # Integral_0^1 sqrt(2*u*eps) du = (2/3) * sqrt(2*eps).
    # h = (1-c)(2+c)/3 ~ eps. sqrt(h) ~ sqrt(eps).
    # Therefore lim_{c->1} eta_diag_opt / sqrt(h) = 2*sqrt(2)/3 = sqrt(8/9) ~ 0.94280904158!
    mp.mp.dps = 80
    exact_lim = 2 * mp.sqrt(2) / 3
    # Verify numerically at c = 1 - 1e-8
    eps = mp.mpf("1e-8")
    c_mp = 1 - eps
    val = mp.quad(lambda u: mp.sqrt(1 - (1 - u * eps) ** 2) * (2 / mp.pi) * mp.ellipe(1 - (1 - u * eps) ** 2), [0, 1])
    m2 = (1 + c_mp + c_mp**2) / 3
    g = (1 + m2) / 2
    h = 1 - m2
    ratio_num = (val / mp.sqrt(g)) / mp.sqrt(h)
    err = abs(ratio_num - exact_lim)
    assert err < mp.mpf("1e-7")
    return {
        "exact_limit_amplitude_ratio": "2*sqrt(2)/3",
        "exact_limit_amplitude_float": float(exact_lim),
        "exact_limit_intensity_ratio": "8/9",
        "exact_limit_intensity_float": 8.0 / 9.0,
        "arb_check_at_1_minus_1e8": float(ratio_num),
        "abs_err_at_1e8": float(err),
    }


def main() -> None:
    enforce_no_optimize()
    sym = sym_verify_frames_and_nogo()
    ceilings = compute_diag_ceilings_arb()
    col_lim = check_collimated_limit_ratio_exact()
    # Clean formula check: at c=0, ratio = ?
    out = {
        "theorem": "T1_kperp_diagonal_scattering_and_planar_bounds",
        "symbolic": sym,
        "numerical": ceilings,
        "collimated_limit_ratio": col_lim,
    }
    path = write_json("results_t1.json", out)
    print(f"T1 PASS -> {path}")
    print(f"  Collimated limit eta_diag/sqrt(h) = {col_lim['exact_limit_amplitude_float']:.12f} (exact 2*sqrt(2)/3, intensity 8/9)")
    print(f"  2D quad check err at c=0.5: {ceilings['quad_2d_cross_check_c_half']['abs_err']:.3e}")


if __name__ == "__main__":
    main()
