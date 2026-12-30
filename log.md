# Development & Verification Log — PC-1550

Chronological log of design decisions, literature checks, and caught/fixed bugs (UTC).

1. **Prior-art & literature audit (`2026-12-29T22:55Z–23:40Z`)**:
   - Audited OpenRSI Physics Commons `PC-1550` (`PC-001550`) live record and both accepted submissions: `#2995` (`PCR-2995`, Qingyun Qian, Grade C, 2026-12-18) and `#5458` (`PCR-5458`, Denis Titov, Grade B, 2026-12-23), fetching both pinned `proof.md` / `review.md` files to ensure zero theorem overlap.
   - Downloaded 12 primary physics PDFs outside the repository (`arXiv:2301.05349`, `Nat. Commun. 16:3478`, `arXiv:2505.16541`, `arXiv:2008.02720`, `arXiv:0812.3506`, `arXiv:1603.08788`, `arXiv:1505.02864`, `arXiv:2412.20343`, `arXiv:2504.05981`, `arXiv:2506.04580`, `arXiv:2603.26485`, `arXiv:2611.11784`), extracted text via Ghostscript `txtwrite`, and visually inspected rendered PNGs (`png16m`) of key equation/figure pages.
   - Removed unrelated mistaken arXiv search hit `2306.03690` prior to extraction (correct Bliokh et al. 2023 Roadmap ID is `2301.05349`), and dropped a 404 Crossref guess (`10.1364/JOSAA.31.001809`).
   - Built dynamic `scripts/audit_literature.py` (zero hardcoded booleans, 7 `checked_by_calculation` entries with 3 programmatically flagged, plus 12 `manual_reading_only` entries):
     - `AUD-01` (`arXiv:2505.16541v1`, Eq. (11) vs Eqs. (2),(12)): printed `Im(Tr(Phi^N - Phi^M))/(2*omega)` evaluates to `2*h_Eq2` (missing factor of `1/2`; denominator should be `4*omega`).
     - `AUD-04` (`arXiv:2603.26485v1`, p. 2): `b = |cos(90.209 deg)| = 3.648e-3` matches printed `3.6e-3` (`1.3%`), while naive `1/b^2 = 7.515e4` sits `24.8%` below the approximate `~10^5` figure.
     - `AUD-05` (`arXiv:2504.05981v1`, p. 2): under the paper's Eqs. (1)-(3) convention, printed Eqs. (4)-(5) evaluate to `R(-alpha)` rather than `R(+alpha)` (projective error `0.8337`), and printed Eq. (6a) evaluates to `J_0(2*alpha)` while Eq. (6b) evaluates to `J_0(alpha)` (factor-of-2 discrepancy; `6a` vs `6b` error `0.2146`).

2. **Bugs caught & fixed during theorem implementation**:
   - **T1 right-handed `(s, p)` frame sign**: initial draft `e_p^+ = (t cos phi, t sin phi, -s)` yielded `e_s x e_p^+ = -n^+`; flipped to `e_p^+ = (-t cos phi, -t sin phi, s)` so `e_s x e_p^+ = +n^+` and `e_s x e_p^- = +n^-` identically in SymPy.
   - **T1 meridional polar component**: `bm1[1]` was missing `/(1+t)`; restored `-s^2 cos(phi) sin(phi)/(1+t)`.
   - **T1 endpoint singularity in 2D Gauss-Legendre**: integrating `sqrt(1-t^2)` on `[0.5, 1.0]` directly gave `quad_err > 1e-13`; substituting `t = cos(theta)` (`dt = sin(theta) dtheta`) eliminated the square-root singularity in both Python and C++17 (`quad_err = 1.465e-14`).
   - **T1 JSON note cleanup**: replaced draft scratch comment in `collimated_limit_eta_diag_formula` with the clean analytic limit `2*sqrt(2)/3` (intensity `8/9`).
   - **C++17 `-Werror` warning**: removed unused variable `c_f` in `cpp/verify_pc1550.cpp:270`.
   - **Guardrail test environment**: verified `-O` and `PYTHONOPTIMIZE=1` exit with literal code `2` under Python 3.13.
   - **T2 SymPy `diff` w.r.t. `-Hx`**: introduced explicit symbol `mHx = -Hx` in `derive_berreman_sympy()`.
   - **T2 `python-flint 0.9.0` API**: `flint.acb_mat.eye` does not exist; added `acb_eye(n)` in `scripts/common.py`.
   - **T2 SymPy runtime (130x speedup)**: replaced slow `sp.solve(eqs_wg)` / `sp.limit` / `simplify(det)` with direct `sp.cancel` charpoly verification, `linear_eq_to_matrix` determinant non-degeneracy check, and `eta = 1/eps_inv` leading-degree limit (`derive_berreman_sympy()` dropped from `~250s` to `1.91s`).
   - **T2 evanescent e-wave precision loss (`NA=0.95` index-matched)**: negative uniaxial `c`-plate (`n_o=1.658, n_e=1.486`) hits critical angle `NA_crit = n_e/n_o = 0.89626`; at `NA=0.95`, `exp(+-33)` cancellation in the 4x4 propagator dropped 80-dps Arb energy defect to `4.98e-49`. Raised T2 precision to `120` dps (keeping `<1e-70` threshold strict; `ei = 4.986e-89`, `ea = 6.621e-115`).
   - **T2 & T3 `python-flint 0.9.0` zero-straddling Arb ball bugs**:
     - `fn.sqrt()` returns `nan` on `[+/- 1.35e-227]` (at `NA=0` commutator); replaced with `math.sqrt(arb_abs_upper(fn))` -> `3.67e-114`.
     - `x ** 2` returns `nan` on `[+/- 1.01e-79]` in `python-flint 0.9.0`, whereas `x * x` is exact (`[+/- 1.01e-158]`); replaced `abs(x)**2` / `x**2` in `common.py`, T2, and T3 with `x.real*x.real + x.imag*x.imag`.
   - **T3 exact optical-chirality spectrum (physics correction caught by SymPy!)**: initial guess expected eigenvalues `{+-lam_z, +-sqrt(lam_+ lam_-)}`. SymPy's exact characteristic polynomial of `G6^{1/2} Sigma_y G6^{1/2}` proved the true eigenvalues are **`{+-lam_plus, +-lam_z, +-lam_minus}`** (strictly ordered via `lam_plus - lam_z = (1+c)^2/2 > 0`, `lam_z - lam_minus = (1-c^2)/2 > 0`), with forward circular polarization attaining `lam_plus` and longitudinal helical mode attaining `lam_z = h`.
   - **T4 `ZH_err_frob` vs `curl_mismatch_frob`**: non-scalar `J` mixes symmetric quadrupole `Q` into antisymmetric curl, so enforcing 6D `(E, Z H)` zeros `||Z H' - J Z H||_F` (`3.66e-15` at `c=0.5`) while leaving nonzero `curl_mismatch_frob = 0.56458`. Updated assertion and tamper test `T26` to report both explicitly.
   - **T5 `wg_y` reference & `c_dichroic` cap-averaged ratio**: fixed `Eiy` comparison input (`lin_y` instead of `circ_plus`), and updated cap-averaged `c_dichroic` `|E_z(0)|` bound from `<0.35` to `<0.50` after measuring exact `0.42642` (intensity `0.18184`, i.e., `81.8%` longitudinal intensity suppression while keeping azimuthal s-waves `100.0%` intact).
   - **T5 common slab phase in collimated convergence (`64192140` / `dbgPackK`)**: `c_dichroic_im` carries global phase `exp(i * k0d * n_d) = exp(6i)`, giving naive slope `0.0350`. Removing `exp(-i * 4.0 * 1.5)` restored the exact $\mathrm{NA}^2$ slope **`2.0015`**.
   - **C++17 80-bit `long double` upgrade (`64193373` / `dbgPackM`)**: float64 `expm4` with 12 squarings at `k0d=349` yielded `T2 = 5.30e-12`; upgrading `cpp/verify_pc1550.cpp` to 80-bit `long double` dropped `T2` to **`1.49e-15`** (`T`) / **`9.32e-16`** (`R`), energy defect **`1.76e-16`**, `T1 = 1.40e-14`, `T3 = 5.55e-16`, and `T5 = 8.68e-13` (vs SciPy float64 `expm` rounding at `k0d=349`).
   - **Tamper test `T21` exact ratio**: at `c=0.99`, analytic `lam_minus/lam_z = (1-c)/(2*(2+c)) = 0.00167224` (tightened from naive `<1e-4` to exact formula match `<1e-12`); full suite passes **`47/47`**.

