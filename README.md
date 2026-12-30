# PC-1550 — Three-Dimensional Nonparaxial Jones Calculus: Planar Maxwell Scattering, Berreman 4×4 Elements, 6D (E, Z H) Focal Control, and Focal-Volume Stability

Partial result for OpenRSI Physics Commons problem **[PC-1550](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1550)** (`PC-001550`): *Three-dimensional generalization of Jones calculus and polarizing elements for nonparaxial fields*.

## Scope & Prior Work

This repository **builds explicitly on** both accepted `PC-1550` submissions — **#2995** (Qingyun Qian, Grade C, 2026-12-18) and **#5458** (Denis Titov, Grade B, 2026-12-23) — with zero theorem overlap claimed. It addresses the specific parts left open by `#2995` and `#5458`: physical polarizing optical elements (exact Maxwell boundary-value / Berreman 4×4 solutions), translation-invariant planar-element realizability ceilings, joint electric–magnetic 6D $(\mathbf{E}(0), Z\mathbf{H}(0))$ focal control and optical chirality bounds, quantitative focal-volume $B_R$ stability, and 3D Gell-Mann polarization-matrix propagation.

**Not claimed / still open:** physical device fabrication, diffraction at finite transverse apertures/stops, broadband dispersion, polarization-dependent real beam splitters, and experimental laboratory measurements.

## Main Results

1. **Theorem 1 (`scripts/prove_theorem_1.py`):** Exact right-handed $(s,p)$ and continuous meridional frames, global $3\times 3$ bidirectional Maxwell embeddings preserving $\mathbf{k}^\pm\cdot\mathbf{E}^\pm=0$, scalar-only focal obstruction for translation-invariant planar plates even at $\mathbf{r}=0$, exact bright-space diagonal action vs non-factorization (`8/133` gap at $c=0.5$) of ideal $p$/$s$-polarizers, and the exact $\mathbf{k}_\perp$-diagonal transverse-to-longitudinal ceiling approaching `2*sqrt(2)/3 = 0.942809` (intensity `8/9`) as $\mathrm{NA}\to 0$.
2. **Theorem 2 (`scripts/prove_theorem_2.py`):** Exact Berreman $4\times 4$ matrix derived directly from Maxwell's curl equations (`1.91s` SymPy proof) and solved at **120-dps `python-flint` Arb** precision for a homeotropic $c$-plate (energy defect `4.99e-89`, zero crosstalk `3.58e-115`, exact $\pi$-ring at $\mathrm{NA}=0.80$, evanescent $e$-wave threshold `NA_crit = 0.89626`), zero- and 5th-order $a$-plates (energy defect `2.09e-111`, exact `11.0x` multi-order drift amplification, nonparaxial commutator $\|[T_a, T_c]\|_F = 2.7703$ at $\mathrm{NA}=0.50$), closed-form wire-grid polarizer (Joule balance `4.59e-120`), longitudinal-suppressing $c$-dichroic plate (`|T_p|^2`: `1.000 -> 0.01343` while `|T_s|^2 = 1.000`), and aplanatic Richards–Wolf radial polarizer (`eta_z = 1.000`).
3. **Theorem 3 (`scripts/prove_theorem_3.py`):** Exact 6D $(\mathbf{E}(0), Z\mathbf{H}(0))$ focal Gram matrix $G_6$ with $\mathcal{O}(1)/\mathcal{O}(\mathrm{NA}^2)/\mathcal{O}(\mathrm{NA}^4)$ eigenvalues, universal EM duality invariance, exact optical-chirality spectrum $\{\pm\lambda_+,\pm\lambda_z,\pm\lambda_-\}$, 2-radius impossibility proof (middle third unpaired), and closed-form 4-radius × 3-azimuth (24-port) continuous-cap realization verified across 10 groups at 80-dps Arb (`7.03e-80`) and 1,000 groups in NumPy (`5.55e-16`).
4. **Theorem 4 (`scripts/prove_theorem_4.py`):** Exact first-order scalar obstruction via $\nabla\cdot(J\mathbf{E})=0$, 11D $[\mathbf{E}, Z\mathbf{H}/\sqrt{2}, Q]$ Maxwell gradient Gram matrix quantifying focal-ball $B_R$ error (showing honest `3D dark=0` vs `6D` tradeoffs and exact spherical-Bessel cross-check `0.999858` at $kR=0.05$).
5. **Theorem 5 (`scripts/prove_theorem_5.py`):** Exact $9\times 9$ Gell-Mann Mueller–Jones propagation (`2.22e-16`), 5-input × 6-element full-Maxwell demonstration at $\mathrm{NA}=0.85$ (`div/curl` residuals `<= 1.67e-11`), and collimated-limit $\mathrm{NA}^2$ convergence (`slope = 2.0015`).
6. **Dynamic primary-source audit (`scripts/audit_literature.py`):** `7` `checked_by_calculation` entries (`3` flagged: `arXiv:2505.16541v1` Eq. (11) factor-of-2 vs Eq. (2); `arXiv:2603.26485v1` `1/b^2=7.515e4` vs `~10^5`; `arXiv:2504.05981v1` Eqs. (4)–(5) yielding $R(-\alpha)$ rather than $R(+\alpha)$ under Eqs. (1)–(3), while Eqs. (6a) and (6b) both match $J_0(\alpha)$ identically using the printed $\alpha/4+\pi/2$ angle) plus `12` `manual_reading_only` entries.

## Reproducing

Requires Python >= 3.10 with `sympy`, `python-flint`, `mpmath`, `numpy`, `scipy`, and `g++` (ISO C++17).

```bash
./verify.sh
```

`./verify.sh` runs T1–T5, `audit_literature.py`, compiles and runs the zero-dependency 80-bit `long double` ISO C++17 cross-check (`-std=c++17 -O2 -Wall -Wextra -Werror`), checks `manifest.json` SHA-256 digests, runs 37 adversarial tamper/guardrail tests, verifies `-O` and `PYTHONOPTIMIZE=1` exit with code `2`, and verifies `PYC_COUNT=0` and `LEAK_HITS=0`.

## Files

- `proof.md` — full mathematical exposition and numerical tables
- `log.md` — chronological development and bug-catch log
- `trace/events.jsonl` — redacted `pc-trace/1` provenance log
- `scripts/common.py`, `scripts/prove_theorem_{1..5}.py`, `scripts/audit_literature.py`, `scripts/compare_cpp.py`, `scripts/check_manifest.py`
- `cpp/verify_pc1550.cpp` — independent ISO C++17 cross-check
- `tests/test_tamper.py` — 37-test adversarial tamper suite
- `data/*.json` — canonical outputs and `audit_report.json`
- `manifest.json` — SHA-256 manifest of repository files
- `verify.sh` — end-to-end verification script
- `LICENSE` — Apache-2.0 (text/data CC BY 4.0)
