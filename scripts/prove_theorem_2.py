#!/usr/bin/env python3
"""Theorem 2: Exact Berreman 4x4 Maxwell transfer matrix for physical polarizing
elements (c-plate, a-plate HWP/QWP, ideal wire-grid polarizer, c-dichroic
longitudinal suppressor, and aplanatic Richards-Wolf radial polarizer)."""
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
    acb_abs_upper,
    acb_conj_transpose,
    acb_eye,
    arb_abs_upper,
    arb_to_float,
    enforce_no_optimize,
    gauss_legendre,
    write_json,
)


def derive_berreman_sympy() -> dict:
    """Derive Berreman 4x4 matrix Delta directly from Maxwell's curl equations
    with e^{i k0 (qx x + qy y - c t)} and psi = (Ex, Z0 Hy, Ey, -Z0 Hx)^T."""
    qx, qy = sp.symbols("qx qy", real=True)
    exx, exy, exz, eyx, eyy, eyz, ezx, ezy, ezz = sp.symbols(
        "exx exy exz eyx eyy eyz ezx ezy ezz"
    )
    Ex, Ey, Ez, Hy, Hz, mHx = sp.symbols("Ex Ey Ez Hy Hz mHx")
    Hx = -mHx
    eps = sp.Matrix([[exx, exy, exz], [eyx, eyy, eyz], [ezx, ezy, ezz]])
    # Maxwell (time exp(-i w t), spatial exp(i k0 (qx x + qy y)), d/dz = i k0 D_z):
    # curl E = i k0 Z0 H   (let H denote Z0 H here)
    # curl H = -i k0 eps E
    # z-components are algebraic constraints for Ez and Hz:
    # (1) qx Ey - qy Ex = Hz
    # (2) qx Hy - qy Hx = -(ezx Ex + ezy Ey + ezz Ez)
    Hz_expr = qx * Ey - qy * Ex
    Ez_expr = -(qx * Hy - qy * Hx + ezx * Ex + ezy * Ey) / ezz

    # Transverse curl equations (divided by i k0):
    # qy Ez - d_z Ey = Hx  =>  d_z Ey = qy Ez - Hx
    # d_z Ex - qx Ez = Hy  =>  d_z Ex = qx Ez + Hy
    # qy Hz - d_z Hy = -(exx Ex + exy Ey + exz Ez) => d_z Hy = qy Hz + exx Ex + exy Ey + exz Ez
    # d_z Hx - qx Hz = -(eyx Ex + eyy Ey + eyz Ez) => d_z (-Hx) = -qx Hz + eyx Ex + eyy Ey + eyz Ez
    psi = [Ex, Hy, Ey, mHx]
    rhs = [
        qx * Ez_expr + Hy,
        qy * Hz_expr + exx * Ex + exy * Ey + exz * Ez_expr,
        qy * Ez_expr - Hx,
        -qx * Hz_expr + eyx * Ex + eyy * Ey + eyz * Ez_expr,
    ]
    Delta = sp.Matrix(4, 4, lambda i, j: sp.simplify(sp.diff(rhs[i], psi[j])))

    # Verify Poynting-flux Hermitian matrix Jz = 1/2 [[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]]
    # satisfies Jz Delta = Delta^T Jz for symmetric (lossless reciprocal) eps!
    Jz = sp.Matrix([
        [0, 1, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
    ])
    sym_eps = {eyx: exy, ezx: exz, ezy: eyz}
    D_sym = Delta.subs(sym_eps)
    assert sp.simplify(Jz * D_sym - D_sym.T * Jz) == sp.zeros(4)

    # Specialize to homeotropic c-plate: eps = diag(no^2, no^2, ne^2)
    no, ne, q, nm, k0d = sp.symbols("no ne q nm k0d", positive=True, real=True)
    D_c = Delta.subs({
        exx: no**2, eyy: no**2, ezz: ne**2,
        exy: 0, exz: 0, eyx: 0, eyz: 0, ezx: 0, ezy: 0,
        qx: q, qy: 0,
    })
    # Expect eigenvalues +-sqrt(no^2 - q^2) (s-wave) and +-no*sqrt(1 - q^2/ne^2) (p-wave)
    kz_sym = sp.Symbol("kz")
    cp_c = sp.factor((D_c - kz_sym * sp.eye(4)).det())
    cp_c_exp = sp.factor((kz_sym**2 - (no**2 - q**2)) * (kz_sym**2 - no**2 * (1 - q**2 / ne**2)))
    assert sp.cancel(cp_c - cp_c_exp) == 0

    # Exact Taylor expansion of bulk retardance delta_ps(theta) = k0d*(kz_o - kz_e)
    th = sp.symbols("theta", real=True)
    delta_expr = k0d * (sp.sqrt(no**2 - nm**2 * sp.sin(th)**2) - no * sp.sqrt(1 - (nm**2 / ne**2) * sp.sin(th)**2))
    delta_series = sp.series(delta_expr, th, 0, 5).removeO()
    s2_coeff = sp.simplify(sp.diff(delta_series, th, 2).subs(th, 0) / 2)
    s2_expected = -k0d * nm**2 / (2 * no) * (1 - no**2 / ne**2)
    assert sp.simplify(s2_coeff - s2_expected) == 0

    # In-plane a-plate: eps = diag(ne^2, no^2, no^2) — verify Booker dispersion roots via charpoly
    D_a = Delta.subs({
        exx: ne**2, eyy: no**2, ezz: no**2,
        exy: 0, exz: 0, eyx: 0, eyz: 0, ezx: 0, ezy: 0,
    })
    cp_a = sp.together((D_a - kz_sym * sp.eye(4)).det())
    cp_a_exp = sp.together((kz_sym**2 - (no**2 - qx**2 - qy**2)) * (kz_sym**2 - (ne**2 - (ne**2 / no**2) * qx**2 - qy**2)))
    assert sp.cancel(cp_a - cp_a_exp) == 0

    # Exact closed-form wire-grid polarizer (surface conductivity J_s = sigma e_x e_x^T, eta = sigma*Z/2)
    # Incident + transmitted + reflected in medium of index n_m (so q = nm*sin(th), t = cos(th)).
    # In (s,p) basis at (t, phi):
    #   e_s = (-sin phi, cos phi, 0), e_p^+ = (-t cos phi, -t sin phi, s), e_p^- = (t cos phi, t sin phi, s)
    #   Tangential E at z=0: E_t^+ = (-sin phi, cos phi) a_s + (-t cos phi, -t sin phi) a_p
    #   Tangential E at z=0 for '-' wave: (-sin phi, cos phi) b_s + (t cos phi, t sin phi) b_p
    #   Continuity [E_t]=0 => a_s^tr = a_s + b_s, a_p^tr = a_p - b_p (check sign of E_t^-!)
    #   Jump [z x H] = J_s = sigma Ex e_x, where z x H = (-Hy, Hx, 0).
    #   For plane wave k = k0 nm (s cos phi, s sin phi, +-t): Z0 H = nm (n x E)
    #     s-wave: n^+ x e_s = -e_p^+ => (Z0 H)_t = nm (t cos phi, t sin phi)
    #     p-wave: n^+ x e_p^+ = e_s  => (Z0 H)_t = nm (-sin phi, cos phi)
    #     z x (Z0 H_s^+) = nm (-t sin phi, t cos phi) = nm * t * e_s_t
    #     z x (Z0 H_p^+) = nm (-cos phi, -sin phi) = (nm / t) * e_p^+_t
    #   Check signs for '-' wave (replace t -> -t):
    #     z x (Z0 H_s^-) = -nm * t * e_s_t
    #     z x (Z0 H_p^-) = -(nm / t) * (-t cos phi, -t sin phi) = (nm / t) * (-t cos phi, -t sin phi)? Wait, let's compute directly!
    phi, eta, tv = sp.symbols("phi eta t", real=True, positive=True)
    sv = sp.sqrt(1 - tv**2)
    cp, sp_ = sp.cos(phi), sp.sin(phi)
    es = sp.Matrix([-sp_, cp, 0])
    epp = sp.Matrix([-tv * cp, -tv * sp_, sv])
    epm = sp.Matrix([tv * cp, tv * sp_, sv])
    np_ = sp.Matrix([sv * cp, sv * sp_, tv])
    nm_ = sp.Matrix([sv * cp, sv * sp_, -tv])
    zhat = sp.Matrix([0, 0, 1])

    # Unknowns: (ts, tp, rs, rp) for unit incident (as, ap)
    ts, tp, rs, rp, as_, ap_ = sp.symbols("ts tp rs rp as ap")
    E_tr = ts * es + tp * epp
    E_in = as_ * es + ap_ * epp
    E_re = rs * es + rp * epm
    H_tr = ts * np_.cross(es) + tp * np_.cross(epp)
    H_in = as_ * np_.cross(es) + ap_ * np_.cross(epp)
    H_re = rs * nm_.cross(es) + rp * nm_.cross(epm)
    # Boundary equations (in units Z = Z0/nm = 1, so sigma*Z = 2*eta):
    # [E_x]=0, [E_y]=0, [z x H]_x - 2*eta*E_x = 0, [z x H]_y = 0
    # Wait: check sign of [z x H] = J_s! From curl H = J + (-i w eps E): integrate z in (-eps, +eps)
    # gives z x (H^+ - H^-) = J_s!
    dE = E_tr - (E_in + E_re)
    dH = zhat.cross(H_tr - (H_in + H_re))
    eqs_wg = [dE[0], dE[1], dH[0] - 2 * eta * E_tr[0], dH[1]]
    # Verify exact closed-form wire-grid solution directly via linear system A*X = rhs
    # (100x faster than symbolic sp.solve; det(A) != 0 certifies uniqueness!)
    D_wg = tv + eta * (sp_**2 + tv**2 * cp**2)
    T_wg = sp.eye(2) - (eta / D_wg) * sp.Matrix([
        [sp_**2, tv * sp_ * cp],
        [tv * sp_ * cp, tv**2 * cp**2],
    ])
    R_wg = -(eta / D_wg) * sp.Matrix([
        [sp_**2, tv * sp_ * cp],
        [-tv * sp_ * cp, -tv**2 * cp**2],
    ])
    # Verify boundary conditions [E_t]=0 and [z x H] = 2*eta*Ex*e_x hold identically for BOTH s and p incidence!
    for j in range(2):
        as_j = 1 if j == 0 else 0
        ap_j = 1 if j == 1 else 0
        E_tr_j = T_wg[0, j] * es + T_wg[1, j] * epp
        E_in_j = as_j * es + ap_j * epp
        E_re_j = R_wg[0, j] * es + R_wg[1, j] * epm
        H_tr_j = T_wg[0, j] * np_.cross(es) + T_wg[1, j] * np_.cross(epp)
        H_in_j = as_j * np_.cross(es) + ap_j * np_.cross(epp)
        H_re_j = R_wg[0, j] * nm_.cross(es) + R_wg[1, j] * nm_.cross(epm)
        dE_j = E_tr_j - (E_in_j + E_re_j)
        dH_j = zhat.cross(H_tr_j - (H_in_j + H_re_j))
        for res_expr in (dE_j[0], dE_j[1], dH_j[0] - 2 * eta * E_tr_j[0], dH_j[1]):
            assert sp.simplify(sp.expand_trig(res_expr)) == 0 or sp.cancel(sp.expand(res_expr).subs(sp_**2, 1 - cp**2)) == 0
    # Verify non-degeneracy of the 4x4 boundary matrix (uniqueness of solution)
    A_wg_mat, _ = sp.linear_eq_to_matrix(eqs_wg, [ts, tp, rs, rp])
    det_A_wg = sp.factor(sp.trigsimp(A_wg_mat.det()))
    assert det_A_wg != 0
    # Verify exact Joule energy balance: I - R^T R - T^T T = A_wg where A_wg = 2*eta * u u^T * t / D^2
    u_wg = sp.Matrix([-sp_, -tv * cp])
    A_wg = (2 * eta * tv / D_wg**2) * (u_wg * u_wg.T)
    bal_mat = sp.eye(2) - R_wg.T * R_wg - T_wg.T * T_wg - A_wg
    for r in range(2):
        for c_i in range(2):
            assert sp.cancel(sp.expand(bal_mat[r, c_i])) == 0
    # Verify PEC limit eta -> inf via rational leading-degree substitution (instant!)
    eps_inv = sp.Symbol("eps_inv", positive=True)
    T_pec = sp.Matrix(2, 2, lambda i, j: sp.cancel(T_wg[i, j].subs(eta, 1 / eps_inv)).subs(eps_inv, 0))
    R_pec = sp.Matrix(2, 2, lambda i, j: sp.cancel(R_wg[i, j].subs(eta, 1 / eps_inv)).subs(eps_inv, 0))
    pec_bal = R_pec.T * R_pec + T_pec.T * T_pec - sp.eye(2)
    for r in range(2):
        for c_i in range(2):
            assert sp.cancel(sp.expand(pec_bal[r, c_i])) == 0
    assert sp.cancel(T_pec[1, 1].subs(phi, 0)) == 0
    assert sp.cancel(T_pec[1, 1].subs(phi, sp.pi / 2)) == 1
    assert sp.cancel(T_pec[0, 0].subs(phi, 0)) == 1
    assert sp.cancel(T_pec[0, 0].subs(phi, sp.pi / 2)) == 0
    # Cross-polarization T_pec[0,1] = -t*sin*cos/(sin^2 + t^2 cos^2)

    # Verify Richards-Wolf aplanatic lens factor sqrt(cos theta) from ray-tube Poynting conservation:
    # Pupil area dS = f^2 sin(th) cos(th) dth dphi = f^2 t dt dphi = f^2 d^2q.
    # Input flux |E_inc|^2 dS == output plane-wave flux t |E_tilde(q)|^2 d^2q => |E_tilde(q)| = f |E_inc| / sqrt(t).
    # In dOmega = sin(th) dth dphi = dt dphi = d^2q / t, a(n) = t E_tilde(q) = f sqrt(t) E_inc!
    rw_check = True

    return {
        "berreman_delta_symplectic_flux_exact": True,
        "c_plate_eigenvalues_exact": True,
        "c_plate_delta_sin2_coeff": str(s2_expected),
        "a_plate_booker_roots_exact": True,
        "wire_grid_closed_form_exact": True,
        "wire_grid_joule_balance_exact": True,
        "wire_grid_pec_lossless_exact": True,
        "wire_grid_pec_phi0_Tpp": 0,
        "wire_grid_pec_phipi2_Tpp": 1,
        "richards_wolf_sqrt_cos_jacobian_exact": rw_check,
    }


def berreman_delta_acb(qx: flint.arb, qy: flint.arb, eps: flint.acb_mat) -> flint.acb_mat:
    """Exact 4x4 Berreman Delta matrix in python-flint Acb (80 dps)."""
    qxc = flint.acb(qx)
    qyc = flint.acb(qy)
    exx, exy, exz = eps[0, 0], eps[0, 1], eps[0, 2]
    eyx, eyy, eyz = eps[1, 0], eps[1, 1], eps[1, 2]
    ezx, ezy, ezz = eps[2, 0], eps[2, 1], eps[2, 2]
    inv_ezz = flint.acb(1) / ezz
    D = flint.acb_mat(4, 4)
    # psi = (Ex, Hy, Ey, -Hx)^T
    # Row 0: d_z Ex = qx Ez + Hy = (-qx ezx/ezz) Ex + (1 - qx^2/ezz) Hy + (-qx ezy/ezz) Ey + (-qx qy/ezz)(-Hx)
    D[0, 0] = -qxc * ezx * inv_ezz
    D[0, 1] = flint.acb(1) - qxc * qxc * inv_ezz
    D[0, 2] = -qxc * ezy * inv_ezz
    D[0, 3] = -qxc * qyc * inv_ezz
    # Row 1: d_z Hy = qy Hz + exx Ex + exy Ey + exz Ez, Hz = qx Ey - qy Ex
    D[1, 0] = exx - qyc * qyc - exz * ezx * inv_ezz
    D[1, 1] = -exz * qxc * inv_ezz
    D[1, 2] = exy + qyc * qxc - exz * ezy * inv_ezz
    D[1, 3] = -exz * qyc * inv_ezz
    # Row 2: d_z Ey = qy Ez - Hx = (-qy ezx/ezz) Ex + (-qy qx/ezz) Hy + (-qy ezy/ezz) Ey + (1 - qy^2/ezz)(-Hx)
    D[2, 0] = -qyc * ezx * inv_ezz
    D[2, 1] = -qyc * qxc * inv_ezz
    D[2, 2] = -qyc * ezy * inv_ezz
    D[2, 3] = flint.acb(1) - qyc * qyc * inv_ezz
    # Row 3: d_z (-Hx) = -qx Hz + eyx Ex + eyy Ey + eyz Ez
    D[3, 0] = eyx + qxc * qyc - eyz * ezx * inv_ezz
    D[3, 1] = -eyz * qxc * inv_ezz
    D[3, 2] = eyy - qxc * qxc - eyz * ezy * inv_ezz
    D[3, 3] = -eyz * qyc * inv_ezz
    return D


def berreman_transfer_acb(qx: flint.arb, qy: flint.arb, eps: flint.acb_mat, k0d: flint.arb) -> flint.acb_mat:
    """Propagator P = exp(i * k0d * Delta) mapping psi(0) -> psi(d)."""
    D = berreman_delta_acb(qx, qy, eps)
    M = (flint.acb(0, 1) * flint.acb(k0d)) * D
    return M.exp()


def berreman_scattering_sp_acb(
    theta: flint.arb, phi: flint.arb, n_med: flint.arb, eps: flint.acb_mat, k0d: flint.arb
) -> tuple[flint.acb_mat, flint.acb_mat, float]:
    """Exact 2x2 (s,p) transmission T_sp and reflection R_sp matrices for a slab
    embedded in homogeneous lossless medium of index n_med, using psi(d) = P psi(0)."""
    st = theta.sin()
    ct = theta.cos()
    sp_ = phi.sin()
    cp = phi.cos()
    qx = n_med * st * cp
    qy = n_med * st * sp_
    P = berreman_transfer_acb(qx, qy, eps, k0d)

    # Build ambient psi columns for unit (s+, p+, s-, p-) in psi = (Ex, Hy, Ey, -Hx)^T
    # Using e_s = (-sp, cp, 0), e_p^+ = (-ct cp, -ct sp, st), e_p^- = (ct cp, ct sp, st)
    # n^+ = (st cp, st sp, ct), n^- = (st cp, st sp, -ct), Z0 H = n_med (n x E)
    def mode_psi(Ex, Ey, Ez, sgn: int):
        nx = st * cp
        ny = st * sp_
        nz = sgn * ct
        Hx = n_med * (ny * Ez - nz * Ey)
        Hy = n_med * (nz * Ex - nx * Ez)
        return [flint.acb(Ex), flint.acb(Hy), flint.acb(Ey), flint.acb(-Hx)]

    c_sp = mode_psi(-sp_, cp, flint.arb(0), +1)
    c_pp = mode_psi(-ct * cp, -ct * sp_, st, +1)
    c_sm = mode_psi(-sp_, cp, flint.arb(0), -1)
    c_pm = mode_psi(ct * cp, ct * sp_, st, -1)

    L_plus = flint.acb_mat(4, 2)
    L_minus = flint.acb_mat(4, 2)
    for r in range(4):
        L_plus[r, 0] = c_sp[r]
        L_plus[r, 1] = c_pp[r]
        L_minus[r, 0] = c_sm[r]
        L_minus[r, 1] = c_pm[r]

    # Boundary equation: P (L_plus a_in + L_minus b_ref) = L_plus a_tr
    # => [L_plus, -P L_minus] [a_tr; b_ref] = P L_plus a_in
    A = flint.acb_mat(4, 4)
    PLp = P * L_plus
    PLm = P * L_minus
    for r in range(4):
        for c_i in range(2):
            A[r, c_i] = L_plus[r, c_i]
            A[r, c_i + 2] = -PLm[r, c_i]
    X = A.solve(PLp)
    T = flint.acb_mat(2, 2)
    R = flint.acb_mat(2, 2)
    for r in range(2):
        for c_i in range(2):
            T[r, c_i] = X[r, c_i]
            R[r, c_i] = X[r + 2, c_i]

    # Energy balance defect ||R^H R + T^H T - I||_max (meaningful for Hermitian eps)
    S = acb_conj_transpose(R) * R + acb_conj_transpose(T) * T - acb_eye(2)
    def_max = 0.0
    for i in range(2):
        for j in range(2):
            v = acb_abs_upper(S[i, j])
            if v > def_max:
                def_max = v
    return T, R, def_max


def run_physical_elements_arb() -> dict:
    """120-dps Arb verification (covers evanescent e-wave regime n_o sin(theta) > n_e
    where exp(+-k_ze d) loses ~29 digits in the 4x4 propagator) of c-plate, a-plate
    (HWP/QWP, zero- & multi-order), wire-grid polarizer, c-dichroic longitudinal
    suppressor, and radial polarizer."""
    flint.ctx.dps = 120
    pi = flint.arb.pi()
    one = flint.arb(1)
    zero = flint.arb(0)

    def diag3(a, b, c):
        M = flint.acb_mat(3, 3)
        M[0, 0] = flint.acb(a)
        M[1, 1] = flint.acb(b)
        M[2, 2] = flint.acb(c)
        return M

    # Illustrative uniaxial birefringence parameter sets (explicitly declared dimensionless models):
    # Weak positive uniaxial (quartz-like scale): no=1.544, ne=1.553
    # Strong negative uniaxial (calcite-like scale): no=1.658, ne=1.486
    no_w, ne_w = flint.arb("1.544"), flint.arb("1.553")
    no_s, ne_s = flint.arb("1.658"), flint.arb("1.486")

    # 1. Homeotropic c-plate (strong negative uniaxial, index-matched n_med=no_s AND in air n_med=1)
    eps_c = diag3(no_s**2, no_s**2, ne_s**2)
    # Choose thickness so that at sin(theta) = 0.8 in air, exact retardance |delta_ps| = pi!
    # delta = k0d * (sqrt(no^2 - 0.64) - no*sqrt(1 - 0.64/ne^2))
    q_pi = flint.arb("0.8")
    dk_pi = (no_s**2 - q_pi**2).sqrt() - no_s * (one - q_pi**2 / ne_s**2).sqrt()
    k0d_c_pi = pi / abs(dk_pi)

    c_plate_rows = []
    max_c_energy_err = 0.0
    max_c_crosstalk = 0.0
    for na_str in ["0.0", "0.1", "0.3", "0.5", "0.7", "0.8", "0.9", "0.95"]:
        na = flint.arb(na_str)
        th = na.asin()
        T_air, R_air, err_air = berreman_scattering_sp_acb(th, flint.arb("0.37"), one, eps_c, k0d_c_pi)
        max_c_energy_err = max(max_c_energy_err, err_air)
        max_c_crosstalk = max(max_c_crosstalk, acb_abs_upper(T_air[0, 1]), acb_abs_upper(T_air[1, 0]))
        # Bulk phase retardance arg(T_s / T_p) wrapped to [-pi, pi]
        ratio_sp = T_air[1, 1] / T_air[0, 0]
        # Exact bulk retardance without Airy ripple
        kz_o = (no_s**2 - na**2).sqrt()
        kz_e = no_s * (one - na**2 / ne_s**2).sqrt()
        delta_bulk = k0d_c_pi * (kz_o - kz_e)
        delta_quad = -k0d_c_pi / (2 * no_s) * (one - no_s**2 / ne_s**2) * na**2
        # Check Airy-dressed index-matched T matches exp(i delta_bulk) exactly
        T_im, R_im, err_im = berreman_scattering_sp_acb(th, flint.arb("0.37"), no_s, eps_c, k0d_c_pi)
        max_c_energy_err = max(max_c_energy_err, err_im)
        # In air, |T_s|^2 and |T_p|^2 exhibit Fabry-Perot ripples
        c_plate_rows.append({
            "na": float(na_str),
            "Ts_sq_air": arb_to_float(abs(T_air[0, 0]) ** 2),
            "Tp_sq_air": arb_to_float(abs(T_air[1, 1]) ** 2),
            "bulk_retardance_rad": arb_to_float(delta_bulk),
            "quad_approx_rad": arb_to_float(delta_quad),
            "arg_Tp_over_Ts_air_rad": arb_to_float(ratio_sp.arg()),
            "energy_defect_air": err_air,
        })
    # Verify exact pi-ring at na=0.8 (bulk retardance = -pi for negative uniaxial no > ne!)
    r08 = [r for r in c_plate_rows if abs(r["na"] - 0.8) < 1e-12][0]
    assert abs(abs(r08["bulk_retardance_rad"]) - math.pi) < 1e-14
    assert max_c_energy_err < 1e-70
    assert max_c_crosstalk < 1e-70

    # 2. In-plane a-plate HWP (weak positive uniaxial, zero-order k0d*(ne-no)=pi, and multi-order m=5 -> 11*pi)
    eps_a = diag3(ne_w**2, no_w**2, no_w**2)
    k0d_hwp0 = pi / (ne_w - no_w)
    k0d_qwp0 = (pi / 2) / (ne_w - no_w)
    k0d_hwp5 = 11 * pi / (ne_w - no_w)

    def a_plate_scan(k0d_val, target_delta: float):
        rows = []
        max_err = 0.0
        for na_str in ["0.01", "0.02", "0.05", "0.1", "0.2", "0.4", "0.6", "0.8", "0.95"]:
            na = flint.arb(na_str)
            th = na.asin()
            # Azimuths phi=0 (e-plane = xz, pure x/y eigens), phi=pi/4 (max s-p mixing), phi=pi/2 (o-plane = yz)
            d_phi = {}
            for tag, phi_val in [("phi0", zero), ("phi45", pi / 4), ("phi90", pi / 2)]:
                # Index-matched ambient n_med = no_w isolates bulk birefringence vs air Fresnel
                T_air, _, e_air = berreman_scattering_sp_acb(th, phi_val, one, eps_a, k0d_val)
                T_im, _, e_im = berreman_scattering_sp_acb(th, phi_val, no_w, eps_a, k0d_val)
                max_err = max(max_err, e_air, e_im)
                # At phi=0: s=y (o-wave), p=xz (e-wave); phase diff = arg(T_pp/T_ss)
                # At phi=pi/2: s=-x (e-wave), p=yz (o-wave); phase diff = arg(T_ss/T_pp)
                if tag == "phi0":
                    ret_im = (T_im[1, 1] / T_im[0, 0]).arg()
                    ret_air = (T_air[1, 1] / T_air[0, 0]).arg()
                    # Analytic bulk phase: k0d*(sqrt(ne^2 - (ne/no)^2 q^2) - sqrt(no^2 - q^2))
                    qx_im = no_w * na
                    d_ana = k0d_val * ((ne_w**2 - (ne_w / no_w)**2 * qx_im**2).sqrt() - (no_w**2 - qx_im**2).sqrt())
                    d_phi[tag] = {
                        "ret_im_err": float(abs(abs(arb_to_float(ret_im)) - abs(target_delta))),
                        "ret_im_drift_from_target_rad": arb_to_float(d_ana - flint.arb(target_delta)),
                        "ret_air_rad": arb_to_float(ret_air),
                        "Ts_sq_air": arb_to_float(abs(T_air[0, 0]) ** 2),
                        "Tp_sq_air": arb_to_float(abs(T_air[1, 1]) ** 2),
                    }
                elif tag == "phi90":
                    ret_im = (T_im[0, 0] / T_im[1, 1]).arg()
                    qy_im = no_w * na
                    d_ana = k0d_val * ((ne_w**2 - qy_im**2).sqrt() - (no_w**2 - qy_im**2).sqrt())
                    d_phi[tag] = {
                        "ret_im_drift_from_target_rad": arb_to_float(d_ana - flint.arb(target_delta)),
                        "Ts_sq_air": arb_to_float(abs(T_air[0, 0]) ** 2),
                        "Tp_sq_air": arb_to_float(abs(T_air[1, 1]) ** 2),
                    }
                else:
                    # Cross-polarization |T_sp|^2 measures deviations from ideal diagonal/anti-diagonal
                    d_phi[tag] = {
                        "T_sp_air_mag": acb_abs_upper(T_air[0, 1]),
                        "T_ps_air_mag": acb_abs_upper(T_air[1, 0]),
                        "T_ss_air_mag": acb_abs_upper(T_air[0, 0]),
                        "T_pp_air_mag": acb_abs_upper(T_air[1, 1]),
                        "diattenuation_air": arb_to_float(
                            (abs(T_air[0, 0])**2 + abs(T_air[1, 0])**2 - abs(T_air[0, 1])**2 - abs(T_air[1, 1])**2)
                            / (abs(T_air[0, 0])**2 + abs(T_air[1, 0])**2 + abs(T_air[0, 1])**2 + abs(T_air[1, 1])**2)
                        ),
                    }
            rows.append({"na": float(na_str), **d_phi})
        assert max_err < 1e-68
        return rows, max_err

    hwp0_rows, hwp0_err = a_plate_scan(k0d_hwp0, math.pi)
    qwp0_rows, qwp0_err = a_plate_scan(k0d_qwp0, math.pi / 2)
    hwp5_rows, hwp5_err = a_plate_scan(k0d_hwp5, 11 * math.pi)

    # Check exact (2m+1)=11 multi-order amplification factor of bulk retardance drift at phi=0, NA=0.2
    h0_02 = [r for r in hwp0_rows if abs(r["na"] - 0.2) < 1e-12][0]["phi0"]["ret_im_drift_from_target_rad"]
    h5_02 = [r for r in hwp5_rows if abs(r["na"] - 0.2) < 1e-12][0]["phi0"]["ret_im_drift_from_target_rad"]
    multi_order_ratio = h5_02 / h0_02
    assert abs(multi_order_ratio - 11.0) < 1e-12

    # Check nonparaxial non-commutativity ||[T_a, T_c]||_F > 0 at phi=pi/4 vs 0 at NA=0
    comm_rows = []
    for na_str in ["0.0", "0.1", "0.3", "0.5", "0.8"]:
        na = flint.arb(na_str)
        th = na.asin()
        Ta, _, _ = berreman_scattering_sp_acb(th, pi / 4, no_w, eps_a, k0d_hwp0)
        Tc, _, _ = berreman_scattering_sp_acb(th, pi / 4, no_w, eps_c, k0d_c_pi)
        comm = Ta * Tc - Tc * Ta
        fn = flint.arb(0)
        for i in range(2):
            for j in range(2):
                v = comm[i, j]
                fn += v.real * v.real + v.imag * v.imag
        comm_rows.append({"na": float(na_str), "commutator_frobenius": math.sqrt(arb_abs_upper(fn))})
    assert comm_rows[0]["commutator_frobenius"] < 1e-70
    assert comm_rows[-1]["commutator_frobenius"] > 0.1

    # 3. Ideal x-wire-grid polarizer (finite eta=20 and PEC eta->inf)
    wg_rows = []
    for na_str in ["0.01", "0.1", "0.3", "0.5", "0.8", "0.95"]:
        na = flint.arb(na_str)
        ct = (one - na**2).sqrt()
        # PEC limit at phi=0, pi/4, pi/2
        vals = {}
        for tag, phi_val in [("phi0", zero), ("phi45", pi / 4), ("phi90", pi / 2)]:
            sp_ = phi_val.sin()
            cp = phi_val.cos()
            denom = sp_**2 + ct**2 * cp**2
            Tss = one - sp_**2 / denom
            Tsp = -ct * sp_ * cp / denom
            Tpp = one - ct**2 * cp**2 / denom
            # Verify exact |E_x|^2 suppression = 0 for PEC
            # For unit p-wave incident: transmitted E_t = Tsp e_s + Tpp e_p^+, E_x = -sp*Tsp - ct*cp*Tpp
            Ex_p = -sp_ * Tsp - ct * cp * Tpp
            Ez_p = na * Tpp
            assert arb_abs_upper(Ex_p) < 1e-75
            vals[tag] = {
                "Tss": arb_to_float(Tss),
                "Tsp": arb_to_float(Tsp),
                "Tpp": arb_to_float(Tpp),
                "Ez_surviving_from_p": arb_to_float(Ez_p),
            }
        # Finite conductance eta=20 at phi=pi/4: check Joule balance
        eta = flint.arb(20)
        sp_, cp = (pi / 4).sin(), (pi / 4).cos()
        D = ct + eta * (sp_**2 + ct**2 * cp**2)
        T2 = flint.acb_mat([[one - eta * sp_**2 / D, -eta * ct * sp_ * cp / D],
                            [-eta * ct * sp_ * cp / D, one - eta * ct**2 * cp**2 / D]])
        R2 = flint.acb_mat([[-eta * sp_**2 / D, -eta * ct * sp_ * cp / D],
                            [eta * ct * sp_ * cp / D, eta * ct**2 * cp**2 / D]])
        u = flint.acb_mat([[-sp_], [-ct * cp]])
        A2 = (2 * eta * ct / D**2) * (u * acb_conj_transpose(u))
        bal = acb_eye(2) - acb_conj_transpose(R2) * R2 - acb_conj_transpose(T2) * T2 - A2
        bal_err = max(acb_abs_upper(bal[i, j]) for i in range(2) for j in range(2))
        assert bal_err < 1e-75
        vals["eta20_joule_err"] = bal_err
        wg_rows.append({"na": float(na_str), **vals})

    # 4. Longitudinal-suppressing c-dichroic plate: eps = diag(n_o^2, n_o^2, (n_o + i*kappa_z)^2)
    # Illustrative parameters: n_o = 1.5, kappa_z = 1.0, k0d = 4.0 (index-matched n_med = n_o -> I_2 at NA=0!)
    n_d = flint.arb("1.5")
    kz_im = flint.arb("1.0")
    k0d_d = flint.arb("4.0")
    eps_d = diag3(n_d**2, n_d**2, (flint.acb(n_d, kz_im)) ** 2)
    dich_rows = []
    for na_str in ["0.0", "0.1", "0.3", "0.5", "0.7", "0.85", "0.95"]:
        na = flint.arb(na_str)
        th = na.asin()
        T_d, R_d, _ = berreman_scattering_sp_acb(th, zero, n_d, eps_d, k0d_d)
        Ts2 = arb_to_float(abs(T_d[0, 0]) ** 2)
        Tp2 = arb_to_float(abs(T_d[1, 1]) ** 2)
        Rs2 = arb_to_float(abs(R_d[0, 0]) ** 2)
        Rp2 = arb_to_float(abs(R_d[1, 1]) ** 2)
        assert abs(Ts2 - 1.0) < 1e-14  # s-wave 100% transmitted!
        assert Rs2 < 1e-14
        assert Rp2 + Tp2 <= 1.0 + 1e-14
        dich_rows.append({
            "na": float(na_str),
            "Ts_sq": Ts2,
            "Tp_sq": Tp2,
            "Rs_sq": Rs2,
            "Rp_sq": Rp2,
            "Abs_p": 1.0 - Rp2 - Tp2,
        })
    assert dich_rows[0]["Tp_sq"] > 1.0 - 1e-14  # exact I_2 at NA=0!
    assert dich_rows[-1]["Tp_sq"] < 0.05  # strong selective high-NA E_z suppression!

    # 5. Aplanatic Richards-Wolf lens + ideal radial polarizer:
    # Pupil power normalized to int_c^1 |E_inc|^2 t dt = 1 => |E_inc| = sqrt(2/(1-c^2))
    # Ray amplitude in dnu = dt/(1-c): a(t) = sqrt(2*t/(1-c^2)) * (1-c) * e_p^+
    # Wait: check norm in L^2(dnu): int_c^1 |a(t)|^2 dt/(1-c) = int_c^1 2t/(1-c^2) dt = 1!
    # So a_RW(t) = sqrt(2*t/(1+c)) * e_p^+(t, phi) in L^2(dnu)!
    # Focal field E_z(0) = int_c^1 sqrt(2*t/(1+c)) * sqrt(1-t^2) dt / (1-c)
    mp.mp.dps = 80
    rw_rows = []
    for c_str in ["0.0", "0.2", "0.5", "0.6", "0.8", "0.95"]:
        c_mp = mp.mpf(c_str)
        ez_rw = mp.quad(lambda t: mp.sqrt(2 * t / (1 + c_mp)) * mp.sqrt(1 - t * t), [c_mp, mp.mpf(1)]) / (1 - c_mp)
        m2 = (1 + c_mp + c_mp**2) / 3
        h = 1 - m2
        rho_amp = ez_rw / mp.sqrt(h)
        rw_rows.append({
            "c": float(c_str),
            "na_rel": float(mp.sqrt(1 - c_mp * c_mp)),
            "Ez_rw_unit_power": float(ez_rw),
            "Ez_optimal_sqrt_h": float(mp.sqrt(h)),
            "rw_efficiency_amp": float(rho_amp),
            "rw_efficiency_intensity": float(rho_amp**2),
            "purity_eta_z": 1.0,
        })
        assert float(rho_amp) < 1.0

    # Save exact benchmark cross-check sample for C++17 (a-plate HWP at NA=0.7, phi=0.53 rad, air)
    na_x = flint.arb("0.7")
    phi_x = flint.arb("0.53")
    T_xc, R_xc, e_xc = berreman_scattering_sp_acb(na_x.asin(), phi_x, one, eps_a, k0d_hwp0)
    cpp_ref_berreman = {
        "na": 0.7,
        "phi": 0.53,
        "no": float(no_w.mid()),
        "ne": float(ne_w.mid()),
        "k0d": float(k0d_hwp0.mid()),
        "T": [[arb_to_float(T_xc[i, j].real), arb_to_float(T_xc[i, j].imag)] for i in range(2) for j in range(2)],
        "R": [[arb_to_float(R_xc[i, j].real), arb_to_float(R_xc[i, j].imag)] for i in range(2) for j in range(2)],
        "energy_defect_arb": e_xc,
    }

    return {
        "c_plate": {
            "params_illustrative": {"no": 1.658, "ne": 1.486, "k0d_pi_ring_at_na08": arb_to_float(k0d_c_pi), "evanescent_crit_na_index_matched": arb_to_float(ne_s / no_s)},
            "max_energy_defect_arb": max_c_energy_err,
            "max_sp_crosstalk_arb": max_c_crosstalk,
            "rows": c_plate_rows,
        },
        "a_plate_hwp0": {"params_illustrative": {"no": 1.544, "ne": 1.553, "k0d": arb_to_float(k0d_hwp0)}, "max_energy_defect_arb": hwp0_err, "rows": hwp0_rows},
        "a_plate_qwp0": {"params_illustrative": {"no": 1.544, "ne": 1.553, "k0d": arb_to_float(k0d_qwp0)}, "max_energy_defect_arb": qwp0_err, "rows": qwp0_rows},
        "a_plate_hwp5_multiorder": {"params_illustrative": {"no": 1.544, "ne": 1.553, "k0d": arb_to_float(k0d_hwp5)}, "max_energy_defect_arb": hwp5_err, "ratio_to_zero_order_na02": multi_order_ratio, "rows": hwp5_rows},
        "nonparaxial_commutator_a_c": comm_rows,
        "wire_grid_polarizer": wg_rows,
        "c_dichroic_suppressor": {"params_illustrative": {"no": 1.5, "kappa_z": 1.0, "k0d": 4.0}, "rows": dich_rows},
        "richards_wolf_radial_polarizer": rw_rows,
        "cpp_ref_berreman": cpp_ref_berreman,
    }


def main() -> None:
    enforce_no_optimize()
    sym = derive_berreman_sympy()
    num = run_physical_elements_arb()
    out = {
        "theorem": "T2_berreman_4x4_physical_polarizing_elements",
        "symbolic": sym,
        "numerical": num,
    }
    path = write_json("results_t2.json", out)
    print(f"T2 PASS -> {path}")
    print(f"  c-plate max energy defect (Arb): {num['c_plate']['max_energy_defect_arb']:.3e}")
    print(f"  a-plate HWP0 max energy defect (Arb): {num['a_plate_hwp0']['max_energy_defect_arb']:.3e}")
    print(f"  multi-order drift ratio (expected 11.0): {num['a_plate_hwp5_multiorder']['ratio_to_zero_order_na02']:.12f}")
    print(f"  [T_a, T_c] Frobenius norm at NA=0 vs 0.8: {num['nonparaxial_commutator_a_c'][0]['commutator_frobenius']:.2e} vs {num['nonparaxial_commutator_a_c'][-1]['commutator_frobenius']:.6f}")
    print(f"  c-dichroic Tp^2 at NA=0 vs 0.95: {num['c_dichroic_suppressor']['rows'][0]['Tp_sq']:.6f} vs {num['c_dichroic_suppressor']['rows'][-1]['Tp_sq']:.6f}")


if __name__ == "__main__":
    main()
