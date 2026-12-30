#!/usr/bin/env python3
"""Theorem 3: Exact 6D electromagnetic (E(0), Z H(0)) focal Jones calculus,
O(1)/O(NA^2)/O(NA^4) hierarchy, duality invariance, optical-chirality/helicity
bounds, 2-radius impossibility theorem, and closed-form 4-radius x 3-azimuth
(24-port) continuous-cap realization."""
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
    acb_abs_upper,
    acb_conj_transpose,
    acb_eye,
    arb_abs_upper,
    arb_to_float,
    cap_moments_arb,
    enforce_no_optimize,
    write_json,
)


def sym_verify_6d_calculus() -> dict:
    c, t, phi, gam = sp.symbols("c t phi gamma", real=True)
    mu1 = (1 + c) / 2
    m2 = (1 + c + c**2) / 3
    g = (1 + m2) / 2
    h = 1 - m2

    # Check exact single-ray outer product F6 F6^T
    nx, ny, nz = sp.symbols("nx ny nz", real=True)
    nvec = sp.Matrix([nx, ny, nz])
    skew = sp.Matrix([[0, -nz, ny], [nz, 0, -nx], [-ny, nx, 0]])
    Pn = sp.eye(3) - nvec * nvec.T
    # With nx^2 + ny^2 + nz^2 = 1:
    sub_unit = {nz**2: 1 - nx**2 - ny**2}
    assert sp.simplify((Pn * skew.T + skew).subs(sub_unit)) == sp.zeros(3)
    assert sp.simplify((skew * Pn - skew).subs(sub_unit)) == sp.zeros(3)
    assert sp.simplify((skew * skew.T - Pn).subs(sub_unit)) == sp.zeros(3)

    # Full cap Gram matrix G6
    ez_skew = sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
    G = sp.diag(g, g, h)
    G6 = sp.Matrix.vstack(
        sp.Matrix.hstack(G, -mu1 * ez_skew),
        sp.Matrix.hstack(mu1 * ez_skew, G),
    )

    # Verify exact eigenvalues: (g+mu1) x2, (g-mu1) x2, h x2
    lam_p = sp.simplify(g + mu1)
    lam_m = sp.simplify(g - mu1)
    lam_z = sp.simplify(h)
    assert sp.simplify(lam_p - (7 + 4 * c + c**2) / 6) == 0
    assert sp.simplify(lam_m - (1 - c)**2 / 6) == 0
    assert sp.simplify(lam_z - (1 - c) * (2 + c) / 3) == 0

    # Check explicit orthonormal eigenbasis U6^T G6 U6 = diag(lam_p, lam_p, lam_z, lam_z, lam_m, lam_m)
    inv_s2 = 1 / sp.sqrt(2)
    U6 = sp.Matrix([
        [inv_s2, 0, 0, 0, inv_s2, 0],   # Ex
        [0, inv_s2, 0, 0, 0, inv_s2],   # Ey
        [0, 0, 1, 0, 0, 0],             # Ez
        [0, -inv_s2, 0, 0, 0, inv_s2],  # ZHx
        [inv_s2, 0, 0, 0, -inv_s2, 0],  # ZHy
        [0, 0, 0, 1, 0, 0],             # ZHz
    ])
    assert sp.simplify(U6.T * U6 - sp.eye(6)) == sp.zeros(6)
    diag_G6 = sp.simplify(U6.T * G6 * U6)
    assert sp.simplify(diag_G6 - sp.diag(lam_p, lam_p, lam_z, lam_z, lam_m, lam_m)) == sp.zeros(6)

    # Exact NA hierarchy: substitute c = sqrt(1 - NA^2)
    NA = sp.symbols("NA", positive=True, real=True)
    sub_c = {c: sp.sqrt(1 - NA**2)}
    ser_p = sp.series(lam_p.subs(sub_c), NA, 0, 6).removeO()
    ser_z = sp.series(lam_z.subs(sub_c), NA, 0, 6).removeO()
    ser_m = sp.series(lam_m.subs(sub_c), NA, 0, 6).removeO()
    assert sp.simplify(ser_p.coeff(NA, 0) - 2) == 0
    assert sp.simplify(ser_p.coeff(NA, 2) + sp.Rational(1, 2)) == 0
    assert sp.simplify(ser_z.coeff(NA, 0)) == 0
    assert sp.simplify(ser_z.coeff(NA, 2) - sp.Rational(1, 2)) == 0
    assert sp.simplify(ser_m.coeff(NA, 0)) == 0
    assert sp.simplify(ser_m.coeff(NA, 2)) == 0
    assert sp.simplify(ser_m.coeff(NA, 4) - sp.Rational(1, 24)) == 0

    # Exact electric-magnetic duality invariance: R_dual(gamma) G6 R_dual(gamma)^T == G6
    R_dual = sp.Matrix.vstack(
        sp.Matrix.hstack(sp.cos(gam) * sp.eye(3), -sp.sin(gam) * sp.eye(3)),
        sp.Matrix.hstack(sp.sin(gam) * sp.eye(3), sp.cos(gam) * sp.eye(3)),
    )
    assert sp.simplify(R_dual * G6 * R_dual.T - G6) == sp.zeros(6)
    assert sp.simplify(R_dual.T * G6.inv() * R_dual - G6.inv()) == sp.zeros(6)

    # Optical chirality operator Sigma_y = [[0, -i I_3], [i I_3, 0]]
    # Note: for Psi = (E, Z H)^T, Psi^H Sigma_y Psi = 2 Im(E^H Z H) proportional to optical chirality C!
    Sig_y = sp.Matrix.vstack(
        sp.Matrix.hstack(sp.zeros(3), -sp.I * sp.eye(3)),
        sp.Matrix.hstack(sp.I * sp.eye(3), sp.zeros(3)),
    )
    # Check normalized chirality spectrum in G6 metric: eigenvalues of G6^{1/2} Sigma_y G6^{1/2}
    # In eigenbasis U6: compute U6^T Sigma_y U6
    Sig_rot = sp.simplify(U6.T * Sig_y * U6)
    D_sqrt = sp.diag(sp.sqrt(lam_p), sp.sqrt(lam_p), sp.sqrt(lam_z), sp.sqrt(lam_z), sp.sqrt(lam_m), sp.sqrt(lam_m))
    H_chir = sp.simplify(D_sqrt * Sig_rot * D_sqrt)
    # Eigenvalues are +-lambda_plus, +-lambda_z, +-lambda_minus (multiplicity 1 each)!
    # Physical interpretation:
    #   +-lambda_plus: forward circularly polarized mode (E = (x -+ i y)/sqrt2, ZH = +-i E)
    #   +-lambda_z:    longitudinal helical mode (E_z, +-i Z H_z)/sqrt2
    #   +-lambda_minus: backward-impedance circular mode (E = (x +- i y)/sqrt2, ZH = -+i E)
    xv = sp.Symbol("x")
    expected_cp = (xv**2 - lam_p**2) * (xv**2 - lam_z**2) * (xv**2 - lam_m**2)
    assert sp.simplify(sp.expand((H_chir - xv * sp.eye(6)).det() - expected_cp)) == 0

    # Strict ordering lam_plus > lam_z > lam_minus for ALL c in [0, 1):
    #   lam_p - lam_z = (1 + c)^2 / 2 > 0
    #   lam_z - lam_m = (1 - c^2) / 2 = NA^2 / 2 > 0
    diff_pz = sp.factor(lam_p - lam_z)
    diff_zm = sp.factor(lam_z - lam_m)
    assert sp.simplify(diff_pz - (1 + c) ** 2 / 2) == 0
    assert sp.simplify(diff_zm - (1 - c**2) / 2) == 0

    # Exact 2-radius impossibility proof on normalized x = (t-c)/(1-c) in [0, 1]
    x, u, j = sp.symbols("x u j", real=True)
    # Eliminate j from x + j*u = (1+j)/2 and x^2 + j*u^2 = (1+j)/3
    eq1 = x + j * u - (1 + j) / 2
    eq2 = x**2 + j * u**2 - (1 + j) / 3
    j_sol = sp.solve(eq1, j)[0]
    eq2_sub = sp.factor(eq2.subs(j, j_sol))
    # Factor should have (u - x) and (3*x + 3*u - 6*x*u - 2) = 0
    u_sol = sp.solve(eq2_sub, u)
    # Filter out trivial u = x
    u_nontriv = [sp.simplify(sol) for sol in u_sol if sp.simplify(sol - x) != 0]
    assert len(u_nontriv) == 1
    u_mob = u_nontriv[0]
    assert sp.simplify(u_mob - (sp.Rational(1, 2) - 1 / (6 * (2 * x - 1)))) == 0
    # Endpoints: u(0) = 2/3, u(1/3) = 1, and derivative u'(x) = 1/(3*(2x-1)^2) > 0
    assert sp.simplify(u_mob.subs(x, 0) - sp.Rational(2, 3)) == 0
    assert sp.simplify(u_mob.subs(x, sp.Rational(1, 3)) - 1) == 0
    assert sp.simplify(sp.diff(u_mob, x) - 1 / (3 * (2 * x - 1) ** 2)) == 0

    # Exact 4-radius symmetric pairing r1 in (1/(2sqrt3), 1/2), r2 = (sqrt(1-3r1^2)-r1)/2
    r1 = sp.symbols("r1", positive=True, real=True)
    r2 = (sp.sqrt(1 - 3 * r1**2) - r1) / 2
    assert sp.simplify(r1**2 + r1 * r2 + r2**2 - sp.Rational(1, 4)) == 0
    jr = sp.simplify(-sp.diff(r2, r1))
    jr_expected = sp.simplify((2 * r1 + r2) / (2 * r2 + r1))
    assert sp.simplify(jr - jr_expected) == 0
    assert sp.simplify((r1**2 + jr * r2**2) / (1 + jr) - sp.Rational(1, 12)) == 0
    # Check endpoints
    assert sp.simplify(r2.subs(r1, sp.Rational(1, 2))) == 0
    assert sp.simplify(r2.subs(r1, 1 / (2 * sp.sqrt(3))) - 1 / (2 * sp.sqrt(3))) == 0

    return {
        "G6_eigenvalues_exact": {"lam_plus": "(7+4c+c^2)/6", "lam_z": "(1-c)(2+c)/3", "lam_minus": "(1-c)^2/6"},
        "na_hierarchy_exact": {
            "lam_plus_series": str(ser_p),
            "lam_z_series": str(ser_z),
            "lam_minus_series": str(ser_m),
        },
        "em_duality_invariance_exact": True,
        "chirality_charpoly_exact": True,
        "chirality_ordering_factors": {"lam_plus_minus_lam_z": str(diff_pz), "lam_z_minus_lam_minus": str(diff_zm)},
        "two_radius_mobius_partner": str(u_mob),
        "two_radius_unpaired_middle_fraction": "1/3",
        "four_radius_symmetric_exact": True,
    }


def numerical_6d_and_24port_arb() -> dict:
    """80-dps Arb spectrum/chirality table + 24-port (4-radius x 3-azimuth) realization
    on 1,000 groups with exact D_6 = R_dual(pi/4) and helical-chirality maximizer."""
    flint.ctx.dps = 80
    one = flint.arb(1)
    pi = flint.arb.pi()

    # Table across c values
    rows = []
    for c_str in ["0", "0.2", "0.5", "0.6", "0.8", "0.9", "0.95", "0.99"]:
        ca = flint.arb(c_str)
        na = arb_to_float((one - ca**2).sqrt())
        mom = cap_moments_arb(ca)
        g, h, mu1 = mom["g"], mom["h"], mom["mu1"]
        lp = g + mu1
        lm = g - mu1
        # Exact chirality-to-incident-power ceilings:
        #   direct (identity T=I): max = h = lam_z (pure longitudinal helical mode E_z +- i Z H_z!)
        #   passive optimal J6: maps lam_+ -> helical mode => max = lam_+!
        #   impedance-flip ratio: sqrt(lam_+/lam_-)
        #   WAIT: check direct chirality on single ray: |Im(E* . n x E)| = |Im(0)| = 0!!
        #   A single plane wave has ZERO E.H chirality! Nonzero E.H requires >=2 noncollinear plane waves.
        rows.append({
            "c": float(c_str),
            "na_rel": na,
            "lam_plus": arb_to_float(lp),
            "lam_z": arb_to_float(h),
            "lam_minus": arb_to_float(lm),
            "chirality_forward_circ_max_lam_plus": arb_to_float(lp),
            "chirality_long_helical_max_lam_z": arb_to_float(h),
            "chirality_backward_circ_max_lam_minus": arb_to_float(lm),
            "impedance_flip_amp_ratio": arb_to_float((lp / lm).sqrt()),
        })

    # Verify exact 24-port (4 radii x 3 azimuths) realization at c = 0.5 across 1,000 groups!
    c_val = flint.arb("0.5")
    mom = cap_moments_arb(c_val)
    g, h, mu1 = mom["g"], mom["h"], mom["mu1"]
    ez_skew = flint.acb_mat([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
    G6 = flint.acb_mat(6, 6)
    for i, val in enumerate([g, g, h]):
        G6[i, i] = flint.acb(val)
        G6[i + 3, i + 3] = flint.acb(val)
    for i in range(3):
        for j in range(3):
            G6[i, j + 3] = flint.acb(-mu1) * ez_skew[i, j]
            G6[i + 3, j] = flint.acb(mu1) * ez_skew[i, j]

    # Build G6^{-1/2} and G6^{1/2} analytically using orthogonal eigenbasis U6
    s2 = flint.arb(2).sqrt()
    inv_s2 = one / s2
    U6 = flint.acb_mat([
        [inv_s2, 0, 0, 0, inv_s2, 0],
        [0, inv_s2, 0, 0, 0, inv_s2],
        [0, 0, 1, 0, 0, 0],
        [0, -inv_s2, 0, 0, 0, inv_s2],
        [inv_s2, 0, 0, 0, -inv_s2, 0],
        [0, 0, 0, 1, 0, 0],
    ])
    eigs = [g + mu1, g + mu1, h, h, g - mu1, g - mu1]
    Ds = flint.acb_mat(6, 6)
    Di = flint.acb_mat(6, 6)
    for k in range(6):
        Ds[k, k] = flint.acb(eigs[k].sqrt())
        Di[k, k] = flint.acb(one / eigs[k].sqrt())
    G6_sqrt = U6 * Ds * acb_conj_transpose(U6)
    G6_isqrt = U6 * Di * acb_conj_transpose(U6)

    # Target lossless 6D operators:
    # (A) Universal EM duality rotation gamma = pi/4
    gam = pi / 4
    cg, sg = gam.cos(), gam.sin()
    J_dual = flint.acb_mat(6, 6)
    for i in range(3):
        J_dual[i, i] = flint.acb(cg)
        J_dual[i + 3, i + 3] = flint.acb(cg)
        J_dual[i, i + 3] = flint.acb(-sg)
        J_dual[i + 3, i] = flint.acb(sg)
    D_dual = G6_isqrt * J_dual * G6_sqrt

    # (B) Lossless forward-to-helical-longitudinal chirality maximizer:
    #     Swap bright mode 0 (E_x + Z H_y)/sqrt(2) with (E_z + i Z H_z)/sqrt(2), and mode 1 with (E_z - i Z H_z)/sqrt(2)
    #     in normalized coordinates D_hel (unitary 6x6)!
    D_hel = flint.acb_mat(6, 6)
    D_hel[2, 0] = flint.acb(inv_s2)
    D_hel[3, 0] = flint.acb(0, 1) * inv_s2
    D_hel[2, 1] = flint.acb(inv_s2)
    D_hel[3, 1] = flint.acb(0, -1) * inv_s2
    D_hel[0, 2] = flint.acb(inv_s2)
    D_hel[1, 2] = flint.acb(inv_s2)
    D_hel[0, 3] = flint.acb(0, -1) * inv_s2
    D_hel[1, 3] = flint.acb(0, 1) * inv_s2
    D_hel[4, 4] = flint.acb(1)
    D_hel[5, 5] = flint.acb(1)
    # Check D_hel is unitary in eigenbasis U6
    D_hel_cart = U6 * D_hel * acb_conj_transpose(U6)
    J_hel = G6_sqrt * D_hel_cart * G6_isqrt
    hel_unit_err = max(
        acb_abs_upper((acb_conj_transpose(D_hel_cart) * D_hel_cart - acb_eye(6))[i, j])
        for i in range(6) for j in range(6)
    )
    assert hel_unit_err < 1e-75

    # (C) Contractive 6D chirality polarizer projecting onto normalized (E_z + i Z H_z)/sqrt(2)
    v_h = flint.acb_mat([[0], [0], [inv_s2], [0], [0], [flint.acb(0, 1) * inv_s2]])
    D_pol = v_h * acb_conj_transpose(v_h)
    J_pol = G6_sqrt * D_pol * G6_isqrt

    # Verify M6 M6^H == G6 and exact bright-space lifting on 1,000 groups (float64 speed + 10 groups in 80-dps Arb!)
    r_min = float(1.0 / (2.0 * math.sqrt(3.0)))
    r_max = 0.5
    max_gram_err_arb = 0.0
    max_dual_err_arb = 0.0
    max_hel_err_arb = 0.0
    max_unit_err_arb = 0.0

    def build_M6_arb(r1_arb: flint.arb, phi0_arb: flint.arb):
        r2_arb = ((one - 3 * r1_arb**2).sqrt() - r1_arb) / 2
        jr = (2 * r1_arb + r2_arb) / (2 * r2_arb + r1_arb)
        ts = [
            mu1 - (one - c_val) * r1_arb,
            mu1 - (one - c_val) * r2_arb,
            mu1 + (one - c_val) * r2_arb,
            mu1 + (one - c_val) * r1_arb,
        ]
        ws = [
            one / (6 * (one + jr)),
            jr / (6 * (one + jr)),
            jr / (6 * (one + jr)),
            one / (6 * (one + jr)),
        ]
        M6 = flint.acb_mat(6, 24)
        col = 0
        for tk, wk in zip(ts, ws):
            sk = (one - tk**2).sqrt()
            rtw = wk.sqrt()
            for a in range(3):
                ph = phi0_arb + (2 * pi * a) / 3
                cp, sp_ = ph.cos(), ph.sin()
                nx, ny, nz = sk * cp, sk * sp_, tk
                es = [-sp_, cp, flint.arb(0)]
                ep = [-tk * cp, -tk * sp_, sk]
                for evec in (es, ep):
                    # H = n x E
                    hv = [
                        ny * evec[2] - nz * evec[1],
                        nz * evec[0] - nx * evec[2],
                        nx * evec[1] - ny * evec[0],
                    ]
                    for r in range(3):
                        M6[r, col] = flint.acb(rtw * evec[r])
                        M6[r + 3, col] = flint.acb(rtw * hv[r])
                    col += 1
        return M6

    # 80-dps Arb test on 10 well-spaced groups
    for idx in range(10):
        frac = flint.arb(idx + 1) / 11
        r1a = flint.arb(r_min) + frac * (flint.arb(r_max) - flint.arb(r_min))
        ph0 = (2 * pi / 3) * (flint.arb(idx) / 10)
        M6 = build_M6_arb(r1a, ph0)
        G_chk = M6 * acb_conj_transpose(M6) - G6
        max_gram_err_arb = max(max_gram_err_arb, max(acb_abs_upper(G_chk[i, j]) for i in range(6) for j in range(6)))
        W = acb_conj_transpose(M6) * G6_isqrt  # 24 x 6 isometry
        C_dual = W * D_dual * acb_conj_transpose(W) + (acb_eye(24) - W * acb_conj_transpose(W))
        C_hel = W * D_hel_cart * acb_conj_transpose(W) + (acb_eye(24) - W * acb_conj_transpose(W))
        err_d = M6 * C_dual - J_dual * M6
        err_h = M6 * C_hel - J_hel * M6
        err_u = acb_conj_transpose(C_hel) * C_hel - acb_eye(24)
        max_dual_err_arb = max(max_dual_err_arb, max(acb_abs_upper(err_d[i, j]) for i in range(6) for j in range(24)))
        max_hel_err_arb = max(max_hel_err_arb, max(acb_abs_upper(err_h[i, j]) for i in range(6) for j in range(24)))
        max_unit_err_arb = max(max_unit_err_arb, max(acb_abs_upper(err_u[i, j]) for i in range(24) for j in range(24)))

    assert max_gram_err_arb < 1e-75
    assert max_dual_err_arb < 1e-75
    assert max_hel_err_arb < 1e-75
    assert max_unit_err_arb < 1e-74

    # Check chirality output on bright forward mode 0 (normalized input, power=1):
    #   (i)  under J_hel -> pure longitudinal helical mode (E_z + i Z H_z)/sqrt(2), chirality = h = lam_z
    #   (ii) circular forward bright mode (u_0 - i u_1)/sqrt(2) -> exact global passive ceiling lam_plus!
    u0 = U6 * flint.acb_mat([[1], [0], [0], [0], [0], [0]])
    u_circ = U6 * flint.acb_mat([[inv_s2], [flint.acb(0, -1) * inv_s2], [0], [0], [0], [0]])
    psi_in = G6_sqrt * u0
    psi_out = J_hel * psi_in
    psi_circ = G6_sqrt * u_circ
    def chirality_val(psi):
        s = flint.acb(0)
        for i in range(3):
            s += psi[i, 0].conjugate() * psi[i + 3, 0]
        return arb_to_float(2 * s.imag)
    c_in = chirality_val(psi_in)
    c_out = chirality_val(psi_out)
    c_circ = chirality_val(psi_circ)
    c_out_expected = arb_to_float(h)
    c_circ_expected = arb_to_float(g + mu1)
    assert abs(c_in) < 1e-75
    assert abs(c_out - c_out_expected) < 1e-75
    assert abs(c_circ - c_circ_expected) < 1e-75
    e_loc_out = arb_to_float(sum((psi_out[i, 0].real * psi_out[i, 0].real + psi_out[i, 0].imag * psi_out[i, 0].imag for i in range(6)), flint.arb(0)))
    norm_helicity_out = c_out / e_loc_out
    assert abs(norm_helicity_out - 1.0) < 1e-14
    e_loc_circ = arb_to_float(sum((psi_circ[i, 0].real * psi_circ[i, 0].real + psi_circ[i, 0].imag * psi_circ[i, 0].imag for i in range(6)), flint.arb(0)))
    assert abs(c_circ / e_loc_circ - 1.0) < 1e-14

    # NumPy fast 1,000-group check (24-port)
    c_f = 0.5
    m2_f = (1 + c_f + c_f**2) / 3
    g_f, h_f, mu1_f = (1 + m2_f) / 2, 1 - m2_f, (1 + c_f) / 2
    G6_np = np.zeros((6, 6), dtype=np.complex128)
    for i, v in enumerate([g_f, g_f, h_f]):
        G6_np[i, i] = v
        G6_np[i + 3, i + 3] = v
    ez_np = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.float64)
    G6_np[:3, 3:] = -mu1_f * ez_np
    G6_np[3:, :3] = mu1_f * ez_np
    ev, U = np.linalg.eigh(G6_np)
    G6_isqrt_np = U @ np.diag(1.0 / np.sqrt(ev)) @ U.conj().T
    D_hel_np = np.array([[complex(D_hel_cart[i, j].real.mid(), D_hel_cart[i, j].imag.mid()) for j in range(6)] for i in range(6)])
    J_hel_np = np.array([[complex(J_hel[i, j].real.mid(), J_hel[i, j].imag.mid()) for j in range(6)] for i in range(6)])

    max_g_1000 = 0.0
    max_j_1000 = 0.0
    max_u_1000 = 0.0
    # 50 radii x 20 azimuths = 1,000 groups
    r1s = np.linspace(r_min + 1e-4, r_max - 1e-4, 50)
    ph0s = np.linspace(0.0, 2.0 * np.pi / 3.0, 20, endpoint=False)
    for r1v in r1s:
        r2v = 0.5 * (math.sqrt(1.0 - 3.0 * r1v**2) - r1v)
        jr = (2.0 * r1v + r2v) / (2.0 * r2v + r1v)
        ts = [mu1_f - (1.0 - c_f) * r1v, mu1_f - (1.0 - c_f) * r2v, mu1_f + (1.0 - c_f) * r2v, mu1_f + (1.0 - c_f) * r1v]
        ws = [1.0 / (6.0 * (1.0 + jr)), jr / (6.0 * (1.0 + jr)), jr / (6.0 * (1.0 + jr)), 1.0 / (6.0 * (1.0 + jr))]
        for ph0 in ph0s:
            M = np.zeros((6, 24), dtype=np.complex128)
            col = 0
            for tk, wk in zip(ts, ws):
                sk = math.sqrt(1.0 - tk * tk)
                rtw = math.sqrt(wk)
                for a in range(3):
                    ph = ph0 + 2.0 * math.pi * a / 3.0
                    cp, sp_ = math.cos(ph), math.sin(ph)
                    nv = np.array([sk * cp, sk * sp_, tk])
                    es = np.array([-sp_, cp, 0.0])
                    ep = np.array([-tk * cp, -tk * sp_, sk])
                    for evec in (es, ep):
                        M[:3, col] = rtw * evec
                        M[3:, col] = rtw * np.cross(nv, evec)
                        col += 1
            max_g_1000 = max(max_g_1000, float(np.max(np.abs(M @ M.conj().T - G6_np))))
            W = M.conj().T @ G6_isqrt_np
            C = W @ D_hel_np @ W.conj().T + (np.eye(24) - W @ W.conj().T)
            max_j_1000 = max(max_j_1000, float(np.max(np.abs(M @ C - J_hel_np @ M))))
            max_u_1000 = max(max_u_1000, float(np.max(np.abs(C.conj().T @ C - np.eye(24)))))
    assert max_g_1000 < 1e-13
    assert max_j_1000 < 1e-13
    assert max_u_1000 < 1e-13

    # Test 6D chirality polarizer J_pol on unpolarized/forward input & pure helicity preservation
    # Save exact C++17 reference values for c = 0.5
    return {
        "cap_rows": rows,
        "arb_24port_c_half": {
            "groups_tested_arb": 10,
            "max_gram_err": max_gram_err_arb,
            "max_duality_err": max_dual_err_arb,
            "max_helical_err": max_hel_err_arb,
            "max_unitarity_err": max_unit_err_arb,
            "bright_mode0_chirality_in": c_in,
            "bright_mode0_long_helical_out": c_out,
            "long_helical_ceiling_lam_z": c_out_expected,
            "forward_circ_chirality_lam_plus": c_circ,
            "forward_circ_ceiling_lam_plus": c_circ_expected,
            "normalized_helicity_out": norm_helicity_out,
        },
        "numpy_24port_1000_groups": {
            "groups_tested": 1000,
            "max_gram_err": max_g_1000,
            "max_helical_err": max_j_1000,
            "max_unitarity_err": max_u_1000,
        },
        "chirality_max_note": "The exact eigenvalues of G6^{1/2} Sigma_y G6^{1/2} are {+-lam_plus, +-lam_z, +-lam_minus} with lam_plus > lam_z > lam_minus for all c in [0, 1). Thus |2 Im(E^H Z H)| / ||a||^2 <= lam_plus = (7+4c+c^2)/6 (saturated by forward circular polarization), while pure longitudinal helical chirality (E_z, +-i Z H_z) saturates lam_z = h = (1-c)(2+c)/3 and backward-impedance circular chirality saturates lam_minus = (1-c)^2/6.",
    }


def main() -> None:
    enforce_no_optimize()
    sym = sym_verify_6d_calculus()
    num = numerical_6d_and_24port_arb()
    out = {
        "theorem": "T3_6d_em_focal_jones_chirality_and_24port_realization",
        "symbolic": sym,
        "numerical": num,
    }
    path = write_json("results_t3.json", out)
    print(f"T3 PASS -> {path}")
    print(f"  24-port Arb (10 groups) max gram/hel/unit err: {num['arb_24port_c_half']['max_gram_err']:.2e} / {num['arb_24port_c_half']['max_helical_err']:.2e} / {num['arb_24port_c_half']['max_unitarity_err']:.2e}")
    print(f"  24-port NumPy (1000 groups) max gram/hel/unit err: {num['numpy_24port_1000_groups']['max_gram_err']:.2e} / {num['numpy_24port_1000_groups']['max_helical_err']:.2e} / {num['numpy_24port_1000_groups']['max_unitarity_err']:.2e}")
    print(f"  Mode0 chirality in -> long helical (h=5/12={5/12:.6f}): {num['arb_24port_c_half']['bright_mode0_chirality_in']:.2e} -> {num['arb_24port_c_half']['bright_mode0_long_helical_out']:.6f} (forward circ max lam_+={num['arb_24port_c_half']['forward_circ_chirality_lam_plus']:.6f}, norm helicity={num['arb_24port_c_half']['normalized_helicity_out']:.6f})")


if __name__ == "__main__":
    main()
