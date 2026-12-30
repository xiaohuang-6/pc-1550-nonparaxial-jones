#!/usr/bin/env python3
"""Shared precision, guard, and serialization helpers for PC-1550."""
from __future__ import annotations

import math
import json
import os
import sys
from pathlib import Path

# Refuse Python optimization flags so all assertions remain active.
if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.dont_write_bytecode = True

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import flint  # noqa: E402

DPS = 80
flint.ctx.dps = DPS
mp.mp.dps = DPS

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def enforce_no_optimize() -> None:
    if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
        sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.\n")
        sys.exit(2)


def arb_abs_upper(x: flint.arb) -> float:
    """Strict floating-point upper bound on |x| for an Arb ball x."""
    return float(abs(x).mid() + abs(x).rad())


def acb_abs_upper(z: flint.acb) -> float:
    """Strict floating-point upper bound on |z| for an Acb ball z."""
    return float(abs(z).mid() + abs(z).rad())


def arb_to_float(x: flint.arb) -> float:
    return float(x.mid())


def arb_mat_max_err(A: flint.arb_mat, B: flint.arb_mat) -> float:
    assert A.nrows() == B.nrows() and A.ncols() == B.ncols()
    m = 0.0
    for i in range(A.nrows()):
        for j in range(A.ncols()):
            v = arb_abs_upper(A[i, j] - B[i, j])
            if v > m:
                m = v
    return m


def acb_mat_max_err(A: flint.acb_mat, B: flint.acb_mat) -> float:
    assert A.nrows() == B.nrows() and A.ncols() == B.ncols()
    m = 0.0
    for i in range(A.nrows()):
        for j in range(A.ncols()):
            v = acb_abs_upper(A[i, j] - B[i, j])
            if v > m:
                m = v
    return m


def arb_mat_op_norm_upper(A: flint.acb_mat) -> float:
    """Upper bound on Frobenius norm (strict upper bound on spectral norm)."""
    s = flint.arb(0)
    for i in range(A.nrows()):
        for j in range(A.ncols()):
            v = A[i, j]
            s += v.real * v.real + v.imag * v.imag
    return math.sqrt(arb_abs_upper(s))


def acb_eye(n: int) -> flint.acb_mat:
    I = flint.acb_mat(n, n)
    one = flint.acb(1)
    for i in range(n):
        I[i, i] = one
    return I


def acb_conj_transpose(A: flint.acb_mat) -> flint.acb_mat:
    r, c = A.nrows(), A.ncols()
    out = flint.acb_mat(c, r)
    for i in range(r):
        for j in range(c):
            out[j, i] = A[i, j].conjugate()
    return out


def np_hermitian_eigvals_max_op(A: np.ndarray) -> float:
    s = np.linalg.svd(A, compute_uv=False)
    return float(s[0])


def gauss_legendre(n: int, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    xm = 0.5 * (b + a)
    xr = 0.5 * (b - a)
    return xm + xr * x, xr * w


def write_json(name: str, payload: dict) -> Path:
    path = DATA_DIR / name
    # Deterministic canonical serialization
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    return path


def cap_moments_arb(c_arb: flint.arb) -> dict[str, flint.arb]:
    """Exact moments <t^p> on [c, 1] with uniform measure dt/(1-c)."""
    one = flint.arb(1)
    m1 = (one + c_arb) / 2
    m2 = (one + c_arb + c_arb**2) / 3
    m3 = (one + c_arb + c_arb**2 + c_arb**3) / 4
    m4 = (one + c_arb + c_arb**2 + c_arb**3 + c_arb**4) / 5
    g = (one + m2) / 2
    h = one - m2
    return {"mu1": m1, "m2": m2, "m3": m3, "m4": m4, "g": g, "h": h}
