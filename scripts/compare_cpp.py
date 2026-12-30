#!/usr/bin/env python3
"""Compare independent C++17 output JSON against Python/SymPy/Arb results."""
from __future__ import annotations

import json
import os
import sys

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import DATA_DIR, enforce_no_optimize, write_json  # noqa: E402


def main() -> None:
    enforce_no_optimize()
    cpp = json.load(open(DATA_DIR / "cpp_out.json", encoding="utf-8"))
    t1 = json.load(open(DATA_DIR / "results_t1.json", encoding="utf-8"))
    t2 = json.load(open(DATA_DIR / "results_t2.json", encoding="utf-8"))
    t3 = json.load(open(DATA_DIR / "results_t3.json", encoding="utf-8"))
    t5 = json.load(open(DATA_DIR / "results_t5.json", encoding="utf-8"))

    # T1
    t1_ref = [r for r in t1["numerical"]["cap_rows"] if abs(r["c"] - 0.5) < 1e-12][0]["eta_diag_x_to_z_opt"]
    t1_err = abs(cpp["T1_eta_diag_c_half"] - t1_ref)

    # T2
    ref2 = t2["numerical"]["cpp_ref_berreman"]
    t2_t_err = max(abs(complex(*cpp["T2_T"][k]) - complex(*ref2["T"][k])) for k in range(4))
    t2_r_err = max(abs(complex(*cpp["T2_R"][k]) - complex(*ref2["R"][k])) for k in range(4))
    t2_err = max(t2_t_err, t2_r_err)

    # T3
    t3_err = float(cpp["T3_max_24port_gram_err"])

    # T5
    ref5 = t5["full_maxwell_demo"]["cpp_ref_rw"]
    t5_e_err = max(abs(complex(*cpp["T5_E"][i]) - complex(ref5["E_re"][i], ref5["E_im"][i])) for i in range(3))
    t5_h_err = max(abs(complex(*cpp["T5_H"][i]) - complex(ref5["H_re"][i], ref5["H_im"][i])) for i in range(3))
    t5_err = max(t5_e_err, t5_h_err)

    assert t1_err < 1e-13, f"T1 mismatch: {t1_err}"
    assert t2_err < 1e-14, f"T2 mismatch vs 120-dps Arb: {t2_err}"
    assert t3_err < 1e-14, f"T3 mismatch: {t3_err}"
    # T5 compares 80-bit long double C++17 against SciPy float64 expm at k0d=349 (~1e-12 float64 rounding)
    assert t5_err < 1e-12, f"T5 mismatch: {t5_err}"

    out = {
        "T1_abs_err": t1_err,
        "T2_abs_err": t2_err,
        "T2_energy_defect": cpp["T2_energy_defect"],
        "T3_max_24port_gram_err": t3_err,
        "T5_abs_err": t5_err,
        "status": "PASS",
    }
    write_json("cpp_crosscheck.json", out)
    print(f"CPP CROSS-CHECK PASS: T1={t1_err:.2e} T2={t2_err:.2e} T3={t3_err:.2e} T5={t5_err:.2e}")


if __name__ == "__main__":
    main()
