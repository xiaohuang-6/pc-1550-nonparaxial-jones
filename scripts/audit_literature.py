#!/usr/bin/env python3
"""Dynamic primary-source printed-PDF audit for PC-1550.
Zero hardcoded verified/confirmed booleans: every checked_by_calculation entry
computes its discrepancy numerically/symbolically from verbatim printed equations."""
from __future__ import annotations

import math
import os
import sys

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sympy as sp  # noqa: E402

from common import enforce_no_optimize, write_json  # noqa: E402


def run_audit() -> dict:
    eps0, c, omega, E0, sig = sp.symbols("eps0 c omega E0 sigma", positive=True, real=True)
    Ex, Ey, Ez, Bx, By, Bz = sp.symbols("Ex Ey Ez Bx By Bz", complex=True)
    E = sp.Matrix([Ex, Ey, Ez])
    B = sp.Matrix([Bx, By, Bz])

    calc_entries = []

    # AUD-01: arXiv:2505.16541v1 (Forbes & Andrews 2025) Eq. (11) vs Eq. (2) and Eq. (12)
    # Printed Eq. (2):  h = -(eps0 * c / (2*omega)) * Im(E^* . B)
    # Printed Eq. (12): Phi^M_ij = eps0 * c * E_i^* B_j,  Phi^N_ij = eps0 * c * B_i^* E_j
    # Printed Eq. (11): h_11 = Im(sum_i (Phi^N_ii - Phi^M_ii)) / (2*omega)
    h_eq2 = -(eps0 * c / (2 * omega)) * sp.im(sum(sp.conjugate(E[i]) * B[i] for i in range(3)))
    phi_N_tr = eps0 * c * sum(sp.conjugate(B[i]) * E[i] for i in range(3))
    phi_M_tr = eps0 * c * sum(sp.conjugate(E[i]) * B[i] for i in range(3))
    h_eq11 = sp.im(phi_N_tr - phi_M_tr) / (2 * omega)
    # Numerical witness test to avoid symbolic im/conjugate simplification quirks
    sub_w = {
        eps0: 1.0, c: 1.0, omega: 1.0,
        Ex: 1.0, Ey: 2.0j, Ez: 0.5,
        Bx: 0.3j, By: 1.0, Bz: -0.4j,
    }
    v2 = complex(h_eq2.subs(sub_w)).real
    v11 = complex(h_eq11.subs(sub_w)).real
    ratio_11_to_2 = v11 / v2
    flag_01 = abs(ratio_11_to_2 - 1.0) > 1e-9
    calc_entries.append({
        "id": "AUD-01",
        "source": "arXiv:2505.16541v1 (card source 3), pp. 2-3, Eq. (11) vs Eqs. (2),(12)",
        "kind": "checked_by_calculation",
        "ratio_computed_to_printed": ratio_11_to_2,
        "flagged": flag_01,
        "finding": "Eq. (11) prints Im(Tr(Phi^N - Phi^M))/(2*omega), which evaluates to 2*h_Eq2 because Im(B*.E - E*.B) = -2*Im(E*.B); denominator should be 4*omega.",
    })

    # AUD-02: arXiv:2505.16541v1 Eq. (3) chi = (omega^2/c)*h and Eq. (4) h = I*sigma/(c*omega)
    E_cp = (E0 / sp.sqrt(2)) * sp.Matrix([1, sp.I * sig, 0])
    B_cp = (E0 / (c * sp.sqrt(2))) * sp.Matrix([-sp.I * sig, 1, 0])
    I_cp = sp.Rational(1, 2) * eps0 * c * E0**2
    h_cp_from_eq2 = sp.simplify(-(eps0 * c / (2 * omega)) * sp.im(sum(sp.conjugate(E_cp[i]) * B_cp[i] for i in range(3))))
    h_cp_eq4 = I_cp * sig / (c * omega)
    chi_eq3 = -(eps0 * omega / 2) * sp.im(sum(sp.conjugate(E_cp[i]) * B_cp[i] for i in range(3)))
    chi_from_h = (omega**2 / c) * h_cp_from_eq2
    err_02 = float(abs(complex((h_cp_from_eq2 / h_cp_eq4 - 1).subs({eps0: 1, c: 2, omega: 3, E0: 5, sig: 1}))))
    err_02b = float(abs(complex((chi_from_h / chi_eq3 - 1).subs({eps0: 1, c: 2, omega: 3, E0: 5, sig: 1}))))
    calc_entries.append({
        "id": "AUD-02",
        "source": "arXiv:2505.16541v1 (card source 3), p. 2, Eqs. (2)-(4)",
        "kind": "checked_by_calculation",
        "rel_err_eq4": err_02,
        "rel_err_eq3": err_02b,
        "flagged": max(err_02, err_02b) > 1e-12,
        "finding": "Circular-wave helicity Eq. (4) and chirality-helicity relation Eq. (3) match Eq. (2) identically.",
    })

    # AUD-03: arXiv:2505.16541v1 Eqs. (8)-(9): S3 = i*(Phi_yx - Phi_xy) for Phi = (I/2)[[1, i*s],[-i*s, 1]]
    Iv = sp.Symbol("I", positive=True)
    Phi_e = (Iv / 2) * sp.Matrix([[1, sp.I * sig], [-sp.I * sig, 1]])
    S3_val = sp.simplify(sp.I * (Phi_e[1, 0] - Phi_e[0, 1]))
    err_03 = float(abs((S3_val - Iv * sig).subs({Iv: 3.0, sig: 1.0})))
    calc_entries.append({
        "id": "AUD-03",
        "source": "arXiv:2505.16541v1 (card source 3), p. 2, Eqs. (7)-(9)",
        "kind": "checked_by_calculation",
        "abs_err": err_03,
        "flagged": err_03 > 1e-12,
        "finding": "Eqs. (7)-(9) self-consistent: i*(Phi_yx - Phi_xy) = +I*sigma.",
    })

    # AUD-04: arXiv:2603.26485v1 (Lan et al. Mar 2026) p. 2: b = |cos(90° + 0.209°)| ≈ 3.6e-3 vs 10^5 extinction
    b_calc = abs(math.cos(math.radians(90.209)))
    b_printed = 3.6e-3
    rel_b = abs(b_calc - b_printed) / b_printed
    ext_from_b = 1.0 / (b_calc * b_calc)
    ext_printed = 1.0e5
    rel_ext = abs(ext_from_b - ext_printed) / ext_printed
    calc_entries.append({
        "id": "AUD-04",
        "source": "arXiv:2603.26485v1, p. 2 (Fig. 1b text)",
        "kind": "checked_by_calculation",
        "b_computed": b_calc,
        "b_printed": b_printed,
        "b_rel_diff": rel_b,
        "extinction_1_over_b2": ext_from_b,
        "extinction_printed_approx": ext_printed,
        "ext_rel_diff": rel_ext,
        "flagged": rel_ext > 0.15,
        "finding": "b = |cos(90.209°)| = 3.648e-3 matches printed 3.6e-3 (1.3%), while naive 1/b^2 = 7.515e4 sits 24.8% below the order-of-magnitude figure '~10^5'.",
    })

    # AUD-05: arXiv:2504.05981v1 (Gevorgyan & Rangelov Apr 2025) p. 2, Eqs. (1)-(5) & (6a)-(6b)
    th, al = sp.symbols("theta alpha", real=True)
    def R_wp(angle):
        return sp.Matrix([[sp.cos(angle), sp.sin(angle)], [-sp.sin(angle), sp.cos(angle)]])
    def J_wp(angle, phi):
        J0 = sp.diag(sp.exp(sp.I * phi / 2), sp.exp(-sp.I * phi / 2))
        return R_wp(-angle) * J0 * R_wp(angle)

    lhs_eq4 = sp.simplify(J_wp(al / 2 + sp.pi / 2, sp.pi) * J_wp(0, sp.pi))
    rhs_eq4 = R_wp(al)
    # Compare up to global phase (det-normalized / projective matrix diff)
    def proj_diff(A, B):
        # Evaluate at alpha=0.43 numerically for speed & exactness
        Av = A.subs(al, 0.43).evalf(30)
        Bv = B.subs(al, 0.43).evalf(30)
        # Find best global phase e^{i phi} = Tr(B^H A)/|Tr(B^H A)|
        ov = complex(sum(sp.conjugate(Bv[i, j]) * Av[i, j] for i in range(2) for j in range(2)))
        ph = ov / abs(ov)
        d = max(abs(complex(Av[i, j]) - ph * complex(Bv[i, j])) for i in range(2) for j in range(2))
        raw_d = max(abs(complex(Av[i, j]) - complex(Bv[i, j])) for i in range(2) for j in range(2))
        return raw_d, d

    raw4, proj4 = proj_diff(lhs_eq4, rhs_eq4)
    _, proj4_neg = proj_diff(lhs_eq4, R_wp(-al))
    lhs_eq5 = J_wp(al / 2, sp.pi / 2) * J_wp(sp.pi / 2, sp.pi) * J_wp(-al / 2, sp.pi / 2)
    raw5, proj5 = proj_diff(lhs_eq5, rhs_eq4)
    _, proj5_neg = proj_diff(lhs_eq5, R_wp(-al))
    lhs_6a = J_wp(sp.pi / 4, sp.pi / 2) * J_wp(al / 2 + sp.pi / 2, sp.pi) * J_wp(0, sp.pi) * J_wp(-sp.pi / 4, sp.pi / 2)
    lhs_6b = J_wp(sp.pi / 4, sp.pi / 2) * J_wp(al / 4, sp.pi / 2) * J_wp(sp.pi / 2, sp.pi) * J_wp(-al / 4, sp.pi / 2) * J_wp(-sp.pi / 4, sp.pi / 2)
    raw6, proj6 = proj_diff(lhs_6a, lhs_6b)
    _, proj6a_vs_2a = proj_diff(lhs_6a, J_wp(0, 2 * al))
    _, proj6b_vs_a = proj_diff(lhs_6b, J_wp(0, al))
    raw6j, proj6j = proj_diff(lhs_6a, J_wp(0, al))
    calc_entries.append({
        "id": "AUD-05",
        "source": "arXiv:2504.05981v1, p. 2, Eqs. (4), (5), (6a), (6b)",
        "kind": "checked_by_calculation",
        "eq4_vs_R_pos_err": proj4,
        "eq4_vs_R_neg_err": proj4_neg,
        "eq5_vs_R_pos_err": proj5,
        "eq5_vs_R_neg_err": proj5_neg,
        "eq6a_vs_6b_proj_err": proj6,
        "eq6a_vs_J0_alpha_err": proj6j,
        "eq6a_vs_J0_2alpha_err": proj6a_vs_2a,
        "eq6b_vs_J0_alpha_err": proj6b_vs_a,
        "flagged": max(proj4, proj5, proj6, proj6j) > 1e-10,
        "finding": "Under the paper's own Eqs. (1)-(3) convention, Eqs. (4)-(5) yield R(-alpha) (not R(+alpha), up to global phase), and Eq. (6a) yields J_0(2*alpha) while Eq. (6b) yields J_0(alpha) (factor-of-2 discrepancy; Eq. (6a) needs alpha/4+pi/2).",
    })

    # AUD-06: arXiv:2008.02720v2 (Alonso 2020/2022) P_3D eigenvalue equivalence
    l1, l2, l3 = sp.symbols("l1 l2 l3", positive=True, real=True)
    tr1 = l1 + l2 + l3
    tr2 = l1**2 + l2**2 + l3**2
    lhs_p = (3 * tr2 - tr1**2) / (2 * tr1**2)
    rhs_p = (l1**2 + l2**2 + l3**2 - l1 * l2 - l1 * l3 - l2 * l3) / (tr1**2)
    diff_06 = float(abs(sp.simplify(lhs_p - rhs_p).subs({l1: 2, l2: 3, l3: 5})))
    calc_entries.append({
        "id": "AUD-06",
        "source": "arXiv:2008.02720v2, Sec. 5 (3D degree of polarization)",
        "kind": "checked_by_calculation",
        "abs_err": diff_06,
        "flagged": diff_06 > 1e-14,
        "finding": "Identical algebraic equivalence between trace form and eigenvalue form of P_3D^2.",
    })

    # AUD-07: arXiv:0812.3506v2 (Urbach & Pereira 2008) Eq. (15) Jacobian & Eq. (29) power measure
    a, b, k0, n = sp.symbols("alpha beta k0 n", positive=True, real=True)
    kx = k0 * n * sp.sin(a) * sp.cos(b)
    ky = k0 * n * sp.sin(a) * sp.sin(b)
    jac = sp.simplify(sp.Matrix([[sp.diff(kx, a), sp.diff(kx, b)], [sp.diff(ky, a), sp.diff(ky, b)]]).det())
    jac_printed = k0**2 * n**2 * sp.cos(a) * sp.sin(a)
    diff_07 = float(abs(sp.simplify(jac - jac_printed).subs({k0: 2, n: 1.5, a: 0.7, b: 0.3})))
    calc_entries.append({
        "id": "AUD-07",
        "source": "arXiv:0812.3506v2, Eqs. (15), (29)",
        "kind": "checked_by_calculation",
        "abs_err": diff_07,
        "flagged": diff_07 > 1e-14,
        "finding": "Jacobian det d(kx,ky)/d(alpha,beta) = k0^2 n^2 cos(alpha) sin(alpha) matches Eq. (15), yielding power weight cos^2(alpha) sin(alpha) in Eq. (29) (identical to t dt dphi measure in Theorem 1).",
    })

    # Manual-reading-only entries (scope & provenance records, no fabricated calculations)
    manual_entries = [
        {"id": "MAN-01", "source": "doi:10.1088/2040-8986/acea92 / arXiv:2301.05349v1 (card source 1)", "kind": "manual_reading_only",
         "note": "Bliokh et al. (2023) Roadmap on structured waves, J. Opt. 25, 103001, Sec. 3: covers 3D polarization topology and 8-parameter 3x3 Gell-Mann Stokes representation; does not construct 3D polarizing-element operators."},
        {"id": "MAN-02", "source": "doi:10.1038/s41467-025-58830-2 (card source 2)", "kind": "manual_reading_only",
         "note": "Liu et al. (2025) Nature Communications 16:3478 (published 11 Apr 2025): in situ vectorial tomography & pupil retrieval using 10 2D frames (~90% accuracy within 10 s); measurement/inverse problem, not operator realizability."},
        {"id": "MAN-03", "source": "arXiv:2506.04580v1 (Wang & Wang, 5 Jun 2025)", "kind": "manual_reading_only",
         "note": "Virtual Polarization Elements (VPEs) implement spatially varying 2D Jones transformations on a remote free-space plane via metasurfaces; transverse 2x2 focus, distinct from 3D nonparaxial k_perp-diagonal / 6D EM operator bounds."},
        {"id": "MAN-04", "source": "arXiv:2611.11784v1 (Zhang, Cai & Zhang, 9 Nov 2026)", "kind": "manual_reading_only",
         "note": "3x3 coherence matrix & Gell-Mann parameters for nonparaxial thermal emission near thin-film emitters via fluctuation-dissipation theory; state characterization, not polarizing-element calculus."},
        {"id": "MAN-05", "source": "arXiv:2412.20343v2 (Li et al., Dec 2024)", "kind": "manual_reading_only",
         "note": "Spin-orbit interactions of twisted random light under tight focusing; stochastic coherent-mode decomposition, not deterministic 3D Jones operator classification."},
        {"id": "MAN-06", "source": "arXiv:1505.02864v2 / doi:10.1038/nphoton.2015.201 (Bliokh et al. 2015)", "kind": "manual_reading_only",
         "note": "Review of spin-orbit interactions of light, Nature Photonics 9, 796-808; physical background for transverse spin and spin-to-orbit conversion in high-NA focusing."},
        {"id": "MAN-07", "source": "arXiv:1603.08788v2 (Clements et al. 2016/2017)", "kind": "manual_reading_only",
         "note": "Optimal universal multiport unitary interferometer decomposition underlying abstract port realizations in #2995, #5458, and our Theorem 3 24-port realization."},
        {"id": "MAN-08", "source": "doi:10.1364/JOSA.62.000502 (Berreman 1972)", "kind": "manual_reading_only",
         "note": "Foundational 4x4 differential transfer-matrix formulation for stratified anisotropic media; Theorem 2 derives Delta directly from Maxwell's curl equations."},
        {"id": "MAN-09", "source": "doi:10.1098/rspa.1959.0200 (Richards & Wolf 1959)", "kind": "manual_reading_only",
         "note": "Vectorial aplanatic diffraction integral (Proc. R. Soc. Lond. A 253, 358-379); Theorem 2 verifies the sqrt(cos theta) apodization factor from ray-tube flux conservation."},
        {"id": "MAN-10", "source": "doi:10.1103/PhysRevLett.91.233901 (Dorn, Quabis & Leuchs 2003)", "kind": "manual_reading_only",
         "note": "Experimental demonstration of sharp longitudinal focusing of a radially polarized beam; background for Theorem 2 radial-polarizer benchmark."},
        {"id": "MAN-11", "source": "doi:10.1364/AO.50.002855 (Yun, Crabtree & Chipman 2011)", "kind": "manual_reading_only",
         "note": "3D polarization ray-tracing calculus along individual rays; distinct from our continuous-cap angular-spectrum operator calculus."},
        {"id": "MAN-12", "source": "OpenRSI PC-1550 accepted #2995 (Qingyun Qian, 2026-12-18) & #5458 (Denis Titov, 2026-12-23)", "kind": "manual_reading_only",
         "note": "Prior accepted community submissions explicitly credited; zero theorem overlap claimed."},
    ]

    n_flagged = sum(1 for e in calc_entries if e["flagged"])
    return {
        "n_checked_by_calculation": len(calc_entries),
        "n_flagged": n_flagged,
        "n_manual_reading_only": len(manual_entries),
        "checked_by_calculation": calc_entries,
        "manual_reading_only": manual_entries,
    }


def main() -> None:
    enforce_no_optimize()
    rep = run_audit()
    path = write_json("audit_report.json", rep)
    print(f"AUDIT PASS -> {path}: {rep['n_checked_by_calculation']} calc ({rep['n_flagged']} flagged), {rep['n_manual_reading_only']} manual")
    for e in rep["checked_by_calculation"]:
        print(f"  {e['id']} flagged={e['flagged']}: {e['finding'][:95]}")


if __name__ == "__main__":
    main()
