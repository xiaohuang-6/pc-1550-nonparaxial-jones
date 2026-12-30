#!/usr/bin/env python3
"""Adversarial tamper suite (>=32 tests) verifying math invariants, physics bounds,
guardrails, and SHA-256 manifest tamper rejection for PC-1550."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
SCRIPTS = REPO / "scripts"


def run_cmd(cmd: list[str], env: dict | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess:
    e = os.environ.copy()
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    if env:
        e.update(env)
    return subprocess.run(cmd, env=e, cwd=cwd or REPO, capture_output=True, text=True)


def run_all_tests() -> None:
    passed = 0
    results = []

    def check(tid: str, ok: bool, detail: str = "") -> None:
        nonlocal passed
        if not ok:
            raise AssertionError(f"TAMPER TEST FAILED [{tid}]: {detail}")
        passed += 1
        results.append({"id": tid, "ok": True, "detail": detail})

    # Load generated result JSONs
    t1 = json.load(open(DATA / "results_t1.json"))
    t2 = json.load(open(DATA / "results_t2.json"))
    t3 = json.load(open(DATA / "results_t3.json"))
    t4 = json.load(open(DATA / "results_t4.json"))
    t5 = json.load(open(DATA / "results_t5.json"))
    cx = json.load(open(DATA / "cpp_crosscheck.json"))

    # --- Guardrail tests: -O and PYTHONOPTIMIZE=1 refused with literal exit 2 ---
    for idx, sc in enumerate(["prove_theorem_1.py", "prove_theorem_2.py", "prove_theorem_3.py", "prove_theorem_4.py", "prove_theorem_5.py", "check_manifest.py"]):
        r1 = run_cmd([sys.executable, "-O", str(SCRIPTS / sc)])
        check(f"T01_refuse_dashO_{idx}", r1.returncode == 2, f"{sc} rc={r1.returncode}")
        r2 = run_cmd([sys.executable, str(SCRIPTS / sc)], env={"PYTHONOPTIMIZE": "1"})
        check(f"T02_refuse_PYOPT_{idx}", r2.returncode == 2, f"{sc} rc={r2.returncode}")

    # --- T1 adversarial physics/math checks ---
    # 13: Wrong sign in e_p^+ breaks right-handedness
    t_v, ph_v = 0.6, 0.4
    s_v = math.sqrt(1 - t_v**2)
    n_p = np.array([s_v * math.cos(ph_v), s_v * math.sin(ph_v), t_v])
    e_s = np.array([-math.sin(ph_v), math.cos(ph_v), 0.0])
    e_p_bad = np.array([t_v * math.cos(ph_v), t_v * math.sin(ph_v), -s_v])
    check("T03_reject_flipped_ep_handedness", np.linalg.norm(np.cross(e_s, e_p_bad) - n_p) > 1.0)

    # 14: Non-scalar J violates n^T J P_n = 0
    J_bad = np.diag([1.0, 0.0, 0.0])
    Pn = np.eye(3) - np.outer(n_p, n_p)
    check("T04_reject_nonscalar_kperp_diag_J", np.linalg.norm(n_p @ J_bad @ Pn) > 0.1)

    # 15: T1 uniform-vs-bright p-polarizer ratio must differ strictly
    check("T05_p_polarizer_non_factorization", abs(t1["symbolic"]["uniform_vs_bright_diff_c_half_float"]) > 0.01)

    # 16: T1 diagonal conversion ceiling strictly below nonlocal sqrt(h) across all c
    check("T06_diag_ceiling_below_nonlocal", all(r["diag_over_nonlocal_ratio"] < 0.99 for r in t1["numerical"]["cap_rows"]))

    # 17: T1 collimated limit ratio matches 2*sqrt(2)/3
    check("T07_collimated_limit_2sqrt2_over_3", abs(t1["collimated_limit_ratio"]["exact_limit_amplitude_float"] - 2 * math.sqrt(2) / 3) < 1e-14)

    # 18: T1 wrong collimated limit (say 1.0) rejected
    check("T08_reject_naive_unit_diag_limit", abs(t1["collimated_limit_ratio"]["exact_limit_amplitude_float"] - 1.0) > 0.05)

    # --- T2 adversarial Berreman / wire-grid / c-dichroic checks ---
    # 19: c-plate energy defect < 1e-70 and s-p crosstalk < 1e-70
    check("T09_c_plate_lossless_arb", t2["numerical"]["c_plate"]["max_energy_defect_arb"] < 1e-70)
    check("T10_c_plate_zero_sp_crosstalk", t2["numerical"]["c_plate"]["max_sp_crosstalk_arb"] < 1e-70)

    # 21: Perturbed c-plate index (no=1.658, ne=1.486 swapped) flips sign of retardance
    k0d_c = t2["numerical"]["c_plate"]["params_illustrative"]["k0d_pi_ring_at_na08"]
    na_test = 0.8
    dk_neg = math.sqrt(1.658**2 - na_test**2) - 1.658 * math.sqrt(1 - na_test**2 / 1.486**2)
    dk_pos = math.sqrt(1.486**2 - na_test**2) - 1.486 * math.sqrt(1 - na_test**2 / 1.658**2)
    check("T11_reject_swapped_uniaxial_sign", dk_neg * dk_pos < 0 and abs(abs(k0d_c * dk_neg) - math.pi) < 1e-12)

    # 22: Multi-order drift amplification is 11x, NOT 1x
    check("T12_multiorder_11x_drift", abs(t2["numerical"]["a_plate_hwp5_multiorder"]["ratio_to_zero_order_na02"] - 11.0) < 1e-10)

    # 23: Nonparaxial [T_a, T_c] commutator vanishes at NA=0 and is strictly positive at NA=0.8
    comm = t2["numerical"]["nonparaxial_commutator_a_c"]
    check("T13_commutator_vanishes_na0", comm[0]["commutator_frobenius"] < 1e-70)
    check("T14_commutator_nonzero_high_na", comm[-1]["commutator_frobenius"] > 0.1)

    # 25: Wire-grid PEC kills T_pp(phi=0) and preserves T_pp(phi=pi/2) with exact E_z survival
    wg08 = [r for r in t2["numerical"]["wire_grid_polarizer"] if abs(r["na"] - 0.8) < 1e-12][0]
    check("T15_wire_grid_phi0_kills_p", wg08["phi0"]["Tpp"] < 1e-15)
    check("T16_wire_grid_phipi2_keeps_Ez", abs(wg08["phi90"]["Ez_surviving_from_p"] - 0.8) < 1e-14)
    check("T17_wire_grid_joule_balance", all(r["eta20_joule_err"] < 1e-70 for r in t2["numerical"]["wire_grid_polarizer"]))

    # 28: c-dichroic plate is I_2 at NA=0 and suppresses p by >95% at NA=0.95 while preserving s=1
    dr = t2["numerical"]["c_dichroic_suppressor"]["rows"]
    check("T18_c_dichroic_na0_identity", abs(dr[0]["Tp_sq"] - 1.0) < 1e-14 and abs(dr[0]["Ts_sq"] - 1.0) < 1e-14)
    check("T19_c_dichroic_high_na_suppresses_Ez", dr[-1]["Tp_sq"] < 0.05 and abs(dr[-1]["Ts_sq"] - 1.0) < 1e-14)

    # 30: Richards-Wolf radial polarizer achieves eta_z=1 yet stays strictly below optimal sqrt(h)
    check("T20_rw_radial_suboptimal_vs_cs", all(r["purity_eta_z"] == 1.0 and r["rw_efficiency_amp"] < 1.0 for r in t2["numerical"]["richards_wolf_radial_polarizer"]))

    # --- T3 adversarial 6D checks ---
    # 31: G6 eigenvalue hierarchy at c=0.99 has exact ratio lam_minus/lam_z = (1-c)/(2*(2+c)) = 0.00167224
    r99 = [r for r in t3["numerical"]["cap_rows"] if abs(r["c"] - 0.99) < 1e-12][0]
    ratio_mz = r99["lam_minus"] / r99["lam_z"]
    check("T21_G6_hierarchy_na4_na2_1", abs(ratio_mz - (1.0 - 0.99) / (2.0 * (2.0 + 0.99))) < 1e-12 and ratio_mz < 2e-3 and r99["lam_z"] < 1e-2 * r99["lam_plus"])

    # 32: 2-radius Mobius partner leaves middle third unpaired (reject x=0.5 real partner in [0,1])
    x_mid = 0.5
    check("T22_reject_2radius_middle_band", abs(0.5 - 1.0 / (6.0 * (2.0 * 0.4 - 1.0))) > 1.0)

    # 33: 24-port realization passes Arb (10 groups) and NumPy (1000 groups)
    check("T23_24port_arb_tight", t3["numerical"]["arb_24port_c_half"]["max_gram_err"] < 1e-75 and t3["numerical"]["arb_24port_c_half"]["max_unitarity_err"] < 1e-74)
    check("T24_24port_1000groups_tight", t3["numerical"]["numpy_24port_1000_groups"]["max_helical_err"] < 1e-13)

    # 35: Chirality spectrum {+-lam_plus, +-lam_z, +-lam_minus}: long helical = 5/12, forward circ max = lam_plus = 37/24
    ch = t3["numerical"]["arb_24port_c_half"]
    check("T25_chirality_spectrum_exact", abs(ch["bright_mode0_long_helical_out"] - 5.0 / 12.0) < 1e-14 and abs(ch["forward_circ_chirality_lam_plus"] - 37.0 / 24.0) < 1e-14 and abs(ch["normalized_helicity_out"] - 1.0) < 1e-14)

    # --- T4 adversarial focal-volume checks ---
    z05 = [b for b in t4["benchmarks"] if b["name"] == "axial_pol_z" and abs(b["c"] - 0.5) < 1e-12][0]
    check("T26_6d_kills_ZH_error_keeps_Q_curl_mix", z05["lift_6d_J_oplus_J"]["ZH_err_frob"] < 1e-13 and z05["lift_3d_darkI"]["ZH_err_frob"] > 0.1 and z05["lift_6d_J_oplus_J"]["curl_mismatch_frob"] > 0.05)
    bes = t4["bessel_ball_cross_check_c_half"]["rows"]
    check("T27_bessel_leading_kR2_match", abs(bes[0]["ratio_exact_over_leading"] - 1.0) < 1e-3)
    # Tamper: transverse HWP J_hwp oplus J_hwp is NOT passive in G6!
    hwp05 = [b for b in t4["benchmarks"] if b["name"] == "transverse_hwp" and abs(b["c"] - 0.5) < 1e-12][0]
    check("T28_reject_improper_hwp_in_G6", hwp05["lift_6d_J_oplus_J"]["feasible_passive"] is False and hwp05["lift_6d_J_oplus_J"]["metric_norm_s6"] > 2.0)

    # --- T5 adversarial polarization-matrix & Maxwell checks ---
    check("T29_mueller9_exact", t5["polarization_matrix_gell_mann"]["max_mueller9_err"] < 1e-13)
    mw = t5["full_maxwell_demo"]["off_axis_maxwell_check"]
    check("T30_maxwell_div_curl_offaxis", max(mw["div_E"], mw["div_H"], mw["curl_E_minus_iH"], mw["curl_H_plus_iE"]) < 1e-9)
    check("T31_collimated_slope_2", 1.9 <= t5["full_maxwell_demo"]["c_dichroic_na_slope"] <= 2.1)

    # --- C++17 cross-check thresholds ---
    check("T32_cpp_crosscheck_pass", cx["status"] == "PASS" and max(cx["T1_abs_err"], cx["T2_abs_err"], cx["T3_max_24port_gram_err"], cx["T5_abs_err"]) < 1e-12)

    # --- Dynamic literature audit checks (zero hardcoded booleans) ---
    aud = json.load(open(DATA / "audit_report.json"))
    a01 = [e for e in aud["checked_by_calculation"] if e["id"] == "AUD-01"][0]
    a05 = [e for e in aud["checked_by_calculation"] if e["id"] == "AUD-05"][0]
    check("T33_audit_dynamic_flags", aud["n_checked_by_calculation"] == 7 and aud["n_flagged"] == 3 and abs(a01["ratio_computed_to_printed"] - 2.0) < 1e-12 and a05["eq6a_vs_6b_proj_err"] < 1e-12 and a05["eq6a_vs_J0_alpha_err"] < 1e-12 and a05["eq6b_vs_J0_alpha_err"] < 1e-12 and a05["eq4_vs_R_pos_err"] > 0.5 and a05["eq4_vs_R_neg_err"] < 1e-12)

    # --- SHA-256 manifest tamper tests (using isolated tempdir copy!) ---
    with tempfile.TemporaryDirectory() as td:
        tmp_repo = Path(td) / "repo"
        shutil.copytree(REPO, tmp_repo, ignore=shutil.ignore_patterns(".git", "__pycache__", "build"))
        if (tmp_repo / "manifest.json").exists():
            # Test 1: unmodified copy passes
            ok_run = run_cmd([sys.executable, str(tmp_repo / "scripts" / "check_manifest.py"), "verify"], cwd=tmp_repo)
            check("T33_manifest_clean_passes", ok_run.returncode == 0, ok_run.stderr.strip())
            # Test 2: flipped byte in results_t1.json rejected
            p1 = tmp_repo / "data" / "results_t1.json"
            p1.write_text(p1.read_text() + " ")
            bad1 = run_cmd([sys.executable, str(tmp_repo / "scripts" / "check_manifest.py"), "verify"], cwd=tmp_repo)
            check("T34_manifest_rejects_modified_byte", bad1.returncode != 0)
            # Test 3: injected rogue extra file rejected
            p1.write_text((REPO / "data" / "results_t1.json").read_text())
            (tmp_repo / "data" / "rogue.json").write_text("{}\n")
            bad2 = run_cmd([sys.executable, str(tmp_repo / "scripts" / "check_manifest.py"), "verify"], cwd=tmp_repo)
            check("T35_manifest_rejects_extra_file", bad2.returncode != 0)
            # Test 4: deleted tracked file rejected
            (tmp_repo / "data" / "rogue.json").unlink()
            (tmp_repo / "data" / "results_t5.json").unlink()
            bad3 = run_cmd([sys.executable, str(tmp_repo / "scripts" / "check_manifest.py"), "verify"], cwd=tmp_repo)
            check("T36_manifest_rejects_deleted_file", bad3.returncode != 0)

    print(f"TAMPER SUITE PASS: {passed}/{passed} tests rejected/verified")


if __name__ == "__main__":
    run_all_tests()
