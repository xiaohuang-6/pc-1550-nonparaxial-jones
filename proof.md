# Three-Dimensional Nonparaxial Jones Calculus: Exact Planar Maxwell Scattering Bounds, Physical Berreman Elements, 6D $(\mathbf{E}, Z\mathbf{H})$ Focal Control, and Focal-Volume Stability

**Problem:** [PC-1550](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1550) (`PC-001550`) — *Three-dimensional generalization of Jones calculus and polarizing elements for nonparaxial fields*
**Scope:** **Partial result**, building explicitly on accepted submissions **#2995** (`PCR-2995`, Qingyun Qian, Grade C, 2026-12-18) and **#5458** (`PCR-5458`, Denis Titov, Grade B, 2026-12-23). Zero theorem overlap with `#2995` or `#5458` is claimed.

---

## 0. Prior Work & Mode Class

### Prior accepted PC-1550 submissions credited
- **#2995 (Qingyun Qian, Grade C, 2026-12-18):** Finite resolved equal-flux plane-wave ports with focal map $\mathbf{E}(0) = F\mathbf{a}$ and Gram matrix $G = FF^\dagger$; proves $F\mathbf{a}' = JF\mathbf{a}$ is passively realizable iff $J^\dagger G^{-1} J \le G^{-1}$ and lossless iff $JGJ^\dagger = G$, via ideal universal linear networks.
- **#5458 (Denis Titov, Grade B, 2026-12-23):** Continuous forward circular aperture $\mathcal{C}_c$ with $G = \operatorname{diag}(g,g,h)$; proves two-radius × three-azimuth (12-port) mixing realizes all $G$-contractive $3\times 3$ focal maps $J$, proves latitude-preserving passive elements forbid universal transverse-to-axial transfer, proves fixed non-scalar $J$ cannot hold on an open spatial region, and constructs a 12-patch rigid-relay constant interferometer. Explicitly leaves open: *physical polarizing devices*, *diffraction/beam-splitter polarization dependence*, and *control beyond a single focal point $\mathbf{r}=0$*.

### Declared mode class & normalization
Fix wavenumber $k = n_{\mathrm{med}} k_0 > 0$, medium impedance $Z = Z_0 / n_{\mathrm{med}}$, time convention $e^{-i\omega t}$, and aperture cutoff $c = \cos\alpha \in [0, 1)$ ($\mathrm{NA}_{\mathrm{rel}} = \sqrt{1-c^2} = \sin\alpha$). Forward and backward unit wavevectors are
$$\mathbf{n}^\pm(t,\phi) = (\sqrt{1-t^2}\cos\phi,\; \sqrt{1-t^2}\sin\phi,\; \pm t)^T, \qquad c \le t \le 1,\; 0 \le \phi < 2\pi,$$
with normalized pupil measure $d\nu = dt\,d\phi / [2\pi(1-c)]$. The Hilbert space of admissible incoming Maxwell modes is
$$\mathcal{H}_c = \left\{ \mathbf{a} \in L^2(\mathcal{C}_c, d\nu; \mathbb{C}^3) : \mathbf{n}^+(t,\phi)\cdot \mathbf{a}(t,\phi) = 0 \text{ a.e.} \right\},$$
with exact normal Poynting flux proportional to $\|\mathbf{a}\|_{L^2(d\nu)}^2$ (since transverse Fourier area $d^2 q = t\,dt\,d\phi$, Fourier density scales as $1/t$, and normal Poynting flux supplies a second factor of $t$). Moments of $t$ on $\mathcal{C}_c$ are $\mu_1 = (1+c)/2$, $m = (1+c+c^2)/3$, $g = (1+m)/2$, and $h = 1-m$.

---

## Theorem 1 — Exact $\mathbf{k}_\perp$-Diagonal Bidirectional Maxwell Scattering Calculus & Planar-Element Bounds (`scripts/prove_theorem_1.py`, `data/results_t1.json`)

1. **Right-handed $(s,p)$ frames & global $3\times 3$ Jones embeddings.** With $s = \sqrt{1-t^2}$, define
   $$\hat{\mathbf{e}}_s = (-\sin\phi,\, \cos\phi,\, 0)^T, \qquad \hat{\mathbf{e}}_p^\pm = (\mp t\cos\phi,\, \mp t\sin\phi,\, s)^T, \qquad B^\pm = [\hat{\mathbf{e}}_s,\, \hat{\mathbf{e}}_p^\pm].$$
   SymPy verifies $\hat{\mathbf{e}}_s \times \hat{\mathbf{e}}_p^\pm = +\mathbf{n}^\pm$, orthonormality, and completeness $B^\pm (B^\pm)^T = I_3 - \mathbf{n}^\pm(\mathbf{n}^\pm)^T = P_{\mathbf{n}^\pm}$. For any laterally homogeneous linear slab separating identical lossless half-spaces with $2\times 2$ scattering blocks $(T_{sp}, R_{sp})$, the global $3\times 3$ transmission and reflection operators
   $$J_{\mathrm{tr}}(\mathbf{q}) = B^+(\mathbf{q})\, T_{sp}(\mathbf{q})\, (B^+(\mathbf{q}))^T, \qquad J_{\mathrm{ref}}(\mathbf{q}) = B^-(\mathbf{q})\, R_{sp}(\mathbf{q})\, (B^+(\mathbf{q}))^T$$
   satisfy $\mathbf{n}^+\cdot J_{\mathrm{tr}} = 0$, $J_{\mathrm{tr}}\mathbf{n}^+ = 0$, $\mathbf{n}^-\cdot J_{\mathrm{ref}} = 0$, $J_{\mathrm{ref}}\mathbf{n}^+ = 0$ identically, and passivity $R_{sp}^\dagger R_{sp} + T_{sp}^\dagger T_{sp} \preceq I_2$ (equality for lossless slabs). The continuous meridional frame $B_{\mathrm{mer}}(\mathbf{q}) = [I_2 - \mathbf{q}\mathbf{q}^T/(1+t);\; -\mathbf{q}^T]$ satisfies $B_{\mathrm{mer}}^T B_{\mathrm{mer}} = I_2$, $B_{\mathrm{mer}}^T \mathbf{n}^+ = 0$, and removes the azimuthal $(s,p)$ coordinate singularity at $\mathbf{q} = 0$.

2. **Scalar-only focal obstruction for translation-invariant planar elements.** For any $\mathbf{k}_\perp$-diagonal operator $T_{\mathrm{diag}}$, imposing $FT_{\mathrm{diag}} = JF$ at the single focus $\mathbf{r}=0$ for all $\mathbf{a} \in \mathcal{H}_c$ forces $\mathbf{n}^T J P_{\mathbf{n}} = 0$ a.e. on $\mathcal{C}_c$, i.e., $(J^T \mathbf{n})\times \mathbf{n} = 0$. Polynomiality in $(n_x, n_y, n_z)$ uniquely forces $J = \lambda I_3$. (Strengthening `#5458`'s open-region obstruction: a uniform flat plate cannot realize *any* non-scalar $3\times 3$ focal law even at a single focal point $\mathbf{r}=0$.) For target $J$, the irreducible pointwise mean-square residual $\mathbb{E}_\nu[\|\mathbf{n}^T J P_{\mathbf{n}}\|^2]$ evaluates in closed form for $J_z = \operatorname{diag}(0,0,1)$ to $m_2 - m_4$: `0.133333` (`c=0`), `0.195833` (`c=0.5`), `0.141013` (`c=0.8`), `0.045957` (`c=0.95`).

3. **Exact bright-space action vs non-factorization of ideal $p$- and $s$-polarizers.** On the three bright inputs $\mathbf{a}_i = P_{\mathbf{n}}\mathbf{e}_i/\sqrt{G_{ii}}$, ideal $\mathbf{k}_\perp$-diagonal $p$- and $s$-polarizers ($P_p = \hat{\mathbf{e}}_p^+(\hat{\mathbf{e}}_p^+)^T$, $P_s = \hat{\mathbf{e}}_s\hat{\mathbf{e}}_s^T$) act diagonally without crosstalk:
   $$J_p^{\mathrm{bright}} = \operatorname{diag}\!\left(\frac{m}{1+m},\, \frac{m}{1+m},\, 1\right), \qquad J_s^{\mathrm{bright}} = \operatorname{diag}\!\left(\frac{1}{1+m},\, \frac{1}{1+m},\, 0\right), \qquad J_p^{\mathrm{bright}} + J_s^{\mathrm{bright}} = I_3.$$
   On the uniform meridional $x$-input $B_{\mathrm{mer}}\mathbf{e}_1$, however, $P_p$ yields exact focal amplitude ratio $(c+1)/(c+3)$ (verified to `5.27e-82` in 80-dps Arb), which differs strictly from $m/(1+m)$ — at $c=0.5$ the difference is exactly **`8/133 = 0.060150375940`** (demonstrating non-factorization off the 3D bright subspace).

4. **Optimal $\mathbf{k}_\perp$-diagonal transverse-to-longitudinal ceiling.** For bright $x$-input $\mathbf{a}_x = P_{\mathbf{n}}\mathbf{e}_x/\sqrt{g}$, pointwise Cauchy–Schwarz gives
   $$\eta_{\mathrm{diag}}^{\mathrm{opt}}(c) = \frac{1}{\sqrt{g}(1-c)} \int_c^1 \sqrt{1-t^2}\,\frac{2}{\pi} E(1-t^2)\,dt < \sqrt{h(c)},$$
   saturated by a lossless ray-local $x\to p$ rotator. Values sit strictly below `#5458`'s nonlocal $\sqrt{h}$ bound across the entire range: `0.726535` vs `0.816497` (`0.8898x`) at $c=0$, `0.594094` vs `0.645497` (`0.9204x`) at $c=0.5$ (2D Gauss–Legendre cross-check via $t=\cos\theta$ substitution agrees to `1.465e-14`), approaching the exact collimated limit
   $$\lim_{c\to 1^-} \frac{\eta_{\mathrm{diag}}^{\mathrm{opt}}(c)}{\sqrt{h(c)}} = \frac{2\sqrt{2}}{3} \approx 0.942809041582 \qquad \left(\text{intensity ratio } \frac{8}{9}\right).$$

---

## Theorem 2 — Exact Berreman $4\times 4$ Maxwell Transfer Matrix for Physical Polarizing Elements (`scripts/prove_theorem_2.py`, `data/results_t2.json`)

With $\boldsymbol{\psi} = (E_x,\, Z_0 H_y,\, E_y,\, -Z_0 H_x)^T$, SymPy derives $\Delta(\mathbf{q}, \boldsymbol{\varepsilon})$ directly from Maxwell's curl equations (`d\psi/dz = i k_0 \Delta \psi`), verifies exact symplectic Poynting-flux symmetry $J_z \Delta = \Delta^T J_z$ for symmetric $\boldsymbol{\varepsilon}$, verifies exact `c`-plate and Booker `a`-plate characteristic polynomials, and solves the 4×4 slab boundary problem at **120-dps `python-flint` Arb** precision (explicitly declared illustrative dimensionless uniaxial parameters):

1. **Homeotropic uniaxial $c$-plate** ($n_o=1.658, n_e=1.486$, $k_0 d = 57.115988$ for a $\pi$-ring at $\mathrm{NA}=0.80$ in air):
   - Zero $s$-$p$ crosstalk (`<= 3.58e-115`), lossless energy defect `<= 4.99e-89` even above the index-matched extraordinary evanescent critical angle $\mathrm{NA}_{\mathrm{crit}} = n_e/n_o = 0.896261$.
   - Exact bulk retardance $\delta_{ps}(\theta) = -\frac{k_0 d\, n_{\mathrm{med}}^2}{2n_o}(1 - n_o^2/n_e^2)\sin^2\theta + \mathcal{O}(\sin^4\theta)$ reaches `+3.14159 rad` at $\mathrm{NA}=0.80$, while the quadratic approximation gives `+2.69958 rad` (`14.1%` underestimate). In air, Fabry–Pérot Airy ripples swing $|T_s|^2$ from `0.97918` (`NA=0.10`) to `0.26873` (`NA=0.95`), while $|T_p|^2$ peaks at `0.99998` near $\mathrm{NA}=0.90$.
2. **In-plane uniaxial $a$-plate** ($n_o=1.544, n_e=1.553$; zero-order HWP $k_0 d = 349.065850$, QWP, and 5th-order $11\pi$ HWP):
   - Lossless energy defect `<= 2.09e-111`. Opposite-signed retardance drift along principal azimuths: at $\mathrm{NA}=0.80$, $\phi=0$ drifts `-1.256637 rad` while $\phi=\pi/2$ drifts `+2.067697 rad`; at $\mathrm{NA}=0.95$, $\phi=\pi/2$ reaches `+6.663255 rad` ($>2\pi$). At $\phi=\pi/4$, air Fresnel diattenuation grows to `-0.03768` at $\mathrm{NA}=0.95$.
   - Multi-order (`m=5`, $11\pi$) drift amplifies by **`10.99999999999994x`** (`11x`) at $\mathrm{NA}=0.20$.
   - **Nonparaxial non-commutativity** $\|[T_a, T_c]\|_F$ at $\phi=\pi/4$ jumps from `3.67e-114` (`NA=0`) to `0.143208` (`NA=0.10`), `1.288101` (`NA=0.30`), `2.770281` (`NA=0.50`), and `2.069635` (`NA=0.80`).
3. **Ideal planar $x$-wire-grid polarizer** ($\mathbf{J}_s = \sigma \hat{\mathbf{x}}\hat{\mathbf{x}}^T$, $\eta = \sigma Z/2$):
   - Closed-form $T_{sp} = I_2 - \frac{\eta}{D}\begin{pmatrix}\sin^2\phi & t\sin\phi\cos\phi \\ t\sin\phi\cos\phi & t^2\cos^2\phi\end{pmatrix}$, $R_{sp} = -\frac{\eta}{D}\begin{pmatrix}\sin^2\phi & t\sin\phi\cos\phi \\ -t\sin\phi\cos\phi & -t^2\cos^2\phi\end{pmatrix}$, $D = t + \eta(\sin^2\phi + t^2\cos^2\phi)$.
   - Exact Joule dissipation identity $I_2 - R^\dagger R - T^\dagger T = \frac{2\eta t}{D^2}\mathbf{u}\mathbf{u}^T$ ($\mathbf{u}=(-\sin\phi, -t\cos\phi)^T$) verified symbolically and to `4.59e-120` in Arb ($\eta=20$).
   - In the PEC limit ($\eta\to\infty$) at $\mathrm{NA}=0.80$: $\phi=0$ yields $(T_{ss}, T_{pp}) = (1, 0)$ ($E_z=0$); $\phi=\pi/2$ yields $(0, 1)$ with **100% longitudinal survival** $E_z = 0.800$; $\phi=\pi/4$ mixes modes (`T_ss=0.264706`, `T_pp=0.735294`, `T_sp=-0.441176`, `E_z=0.588235`).
4. **Longitudinal-suppressing $c$-dichroic slab** ($n_o=1.5, \kappa_z=1.0, k_0 d=4.0$, index-matched):
   - Exact $I_2$ at $\mathrm{NA}=0$ (`|T_s|^2 = |T_p|^2 = 1.000000`). At $\mathrm{NA}=0.95$, $|T_s|^2 = 1.000000$ while $|T_p|^2$ drops to **`0.013430`** (`|R_p|^2 = 0.291208`, `Abs_p = 0.695362`).
5. **Aplanatic Richards–Wolf radial polarizer** ($\sqrt{\cos\theta}$ verified from ray-tube Poynting flux conservation):
   - Pure longitudinal focus $\eta_z = 1.000$ at all $\mathrm{NA}$, with amplitude efficiency $\rho_{\mathrm{RW}}(c) = |E_z(0)|/\sqrt{h(c)}$ spanning `0.83010` ($c=0$), `0.91853` ($c=0.5$), `0.92528` ($c=0.6$), `0.93548` ($c=0.8$), `0.94118` ($c=0.95$).

---

## Theorem 3 — Exact 6D $(\mathbf{E}(0), Z\mathbf{H}(0))$ Focal Jones Calculus, Chirality Spectrum & 24-Port Continuous-Cap Realization (`scripts/prove_theorem_3.py`, `data/results_t3.json`)

Define $\Psi(0) = (\mathbf{E}(0), Z\mathbf{H}(0))^T = F_6\mathbf{a}$ with $F_6(\mathbf{n}) = [P_{\mathbf{n}};\; [\mathbf{n}]_\times]$. The exact $6\times 6$ Gram matrix on $\mathcal{C}_c$ is
$$G_6 = F_6 F_6^\dagger = \begin{pmatrix} G & -\mu_1 [e_z]_\times \\ \mu_1 [e_z]_\times & G \end{pmatrix},$$
with orthonormal eigenbasis $U_6$ and three doubly degenerate eigenvalues forming an exact $\mathcal{O}(1)/\mathcal{O}(\mathrm{NA}^2)/\mathcal{O}(\mathrm{NA}^4)$ hierarchy:
$$\lambda_+ = g+\mu_1 = \frac{7+4c+c^2}{6} = 2 - \frac{\mathrm{NA}^2}{2} - \frac{\mathrm{NA}^4}{12} + \cdots,$$
$$\lambda_z = h = \frac{(1-c)(2+c)}{3} = \frac{\mathrm{NA}^2}{2} + \frac{\mathrm{NA}^4}{24} + \cdots,$$
$$\lambda_- = g-\mu_1 = \frac{(1-c)^2}{6} = \frac{\mathrm{NA}^4}{24} + \cdots.$$

- **Passivity & EM duality:** $\Psi'(0) = \mathcal{J}_6\Psi(0)$ is passively realizable iff $\mathcal{J}_6^\dagger G_6^{-1}\mathcal{J}_6 \preceq G_6^{-1}$ (lossless iff $\mathcal{J}_6 G_6 \mathcal{J}_6^\dagger = G_6$). Universal electric–magnetic duality rotations $R_{\mathrm{dual}}(\gamma) = \begin{pmatrix}\cos\gamma\, I_3 & -\sin\gamma\, I_3 \\ \sin\gamma\, I_3 & \cos\gamma\, I_3\end{pmatrix}$ preserve $G_6$ identically for all $c\in[0,1)$.
- **Exact optical-chirality spectrum (extending Forbes & Andrews 2025 `arXiv:2505.16541` to passive operators):** With $\Sigma_y = \begin{pmatrix}0 & -iI_3 \\ iI_3 & 0\end{pmatrix}$ ($\Psi^\dagger \Sigma_y \Psi = 2\operatorname{Im}(\mathbf{E}^\dagger Z\mathbf{H})$), the exact eigenvalues of $G_6^{1/2}\Sigma_y G_6^{1/2}$ are $\{\pm\lambda_+,\, \pm\lambda_z,\, \pm\lambda_-\}$, strictly ordered by $\lambda_+ - \lambda_z = (1+c)^2/2 > 0$ and $\lambda_z - \lambda_- = (1-c^2)/2 > 0$. Thus $|2\operatorname{Im}(\mathbf{E}^\dagger Z\mathbf{H})|/\|\mathbf{a}\|^2 \le \lambda_+$ (`1.541667 = 37/24` at $c=0.5$, saturated by forward circular polarization), pure longitudinal helical chirality $(\mathbf{E}_z, \pm i Z\mathbf{H}_z)/\sqrt{2}$ saturates $\lambda_z = h$ (`0.416667 = 5/12` at $c=0.5$, normalized helicity `1.000000`), and backward-impedance circular chirality saturates $\lambda_-$ (`0.041667 = 1/24` at $c=0.5$).
- **2-radius impossibility theorem:** On normalized $x = (t-c)/(1-c)\in[0,1]$ ($\mathbb{E}[x]=1/2$, $\mathbb{E}[x^2]=1/3$), eliminating weight ratio $j>0$ forces the unique Möbius partner $u(x) = (3x-2)/[3(2x-1)]$. For $x \in (1/3, 2/3)$, $u(x) \notin [0,1]$, proving **no measurable 2-radius pairing** on $\mathcal{C}_c$ can match $(\mu_1, m)$ simultaneously across the middle third of the aperture.
- **Closed-form 4-radius × 3-azimuth (24-port) continuous-cap realization:** Setting $r_1 \in (1/(2\sqrt{3}), 1/2)$, $r_2 = (\sqrt{1-3r_1^2}-r_1)/2$, $j = (2r_1+r_2)/(2r_2+r_1)$, four radii $t = \mu_1 \pm (1-c)r_{1,2}$ with weights $[1, j, j, 1]/[6(1+j)]$ at 3 azimuths separated by $2\pi/3$ match $(1,\mu_1,m)$ identically and preserve $d\nu$. Verified at $c=0.5$ across 10 groups in 80-dps Arb (`max_gram_err = 7.03e-80`, `max_duality_err = 9.26e-79`, `max_helical_err = 8.39e-79`, `max_unitarity_err = 1.50e-78`) and 1,000 groups in NumPy (`5.55e-16` / `8.33e-16` / `1.22e-15`).

---

## Theorem 4 — Focal-Volume $B_R$ Stability & 11D Maxwell Gradient Decomposition (`scripts/prove_theorem_4.py`, `data/results_t4.json`)

Averaging over a focal ball $B_R = \{\|\mathbf{r}\|\le R\}$ gives $\frac{1}{|B_R|}\int_{B_R} r_i r_j\, d^3\mathbf{r} = \frac{R^2}{5}\delta_{ij}$, so for any $FT=JF$,
$$\frac{1}{|B_R|}\int_{B_R}\|\mathbf{E}'(\mathbf{r}) - J\mathbf{E}(\mathbf{r})\|^2\,d^3\mathbf{r} = \frac{(kR)^2}{5}\|M' - JM\|_F^2 + \mathcal{O}((kR)^4), \qquad M_{ij} = k^{-1}\partial_j E_i(0).$$
- **First-order scalar obstruction:** Requiring $\operatorname{tr}(JM) = 0$ (Gauss's law) for all admissible beams already forces $(J^T\mathbf{n})\times\mathbf{n}=0$, hence $J=\lambda I_3$ at $\mathcal{O}(kR)$.
- **Exact 11D Gram matrix** for $[\mathbf{E}(0)\;(3),\; Z\mathbf{H}(0)/\sqrt{2}\;(3),\; Q\;(5)]$ (orthonormal symmetric traceless quadrupole basis):
  - At $c=0.5$ for `axial_pol_z`: `#5458`'s canonical `3D (dark=I)` lift has `ZH_err_frob = 0.28485`, `beta_sup = 0.041667`, `beta_mean_v11 = 0.012640`. Enforcing `6D (J oplus J)` drives **`ZH_err_frob = 3.66e-15`** identically to zero, while keeping `beta_sup = 0.041667` unchanged and raising `beta_mean_v11` slightly to `0.015152` (honest tradeoff: non-scalar $J$ mixes symmetric $Q$ into antisymmetric curl, leaving `curl_mismatch_frob = 0.56458`). Absorbing dark modes (`3D dark=0`) cuts worst-case ball error nearly in half (`beta_sup = 0.022083`, `beta_mean_v11 = 0.005850`).
  - `linear_pol_x`, `transverse_hwp`, and `xz_swap_metric` are strictly infeasible as $J\oplus J$ in $G_6$ (`metric_norm_s6 = 3.124, 6.083, 4.412` at $c=0.5$), whereas proper `z_pi_rotation` $\operatorname{diag}(-1,-1,1)\oplus\operatorname{diag}(-1,-1,1)$ is lossless (`metric_norm_s6 = 1.000`, `ZH_err_frob = 7.55e-15`).
  - Exact spherical-Bessel ball average $3j_1(kR|\mathbf{n}_1-\mathbf{n}_2|)/(kR|\mathbf{n}_1-\mathbf{n}_2|)$ on the $c=0.5$ $x\text{–}z$ swap agrees with the leading $(kR)^2$ formula to `ratio = 0.999858` at $kR=0.05$ (`0.999433` at $kR=0.10$, `0.997735` at $kR=0.20$).

---

## Theorem 5 — 3D Polarization-Matrix Propagation & Independent-Input Maxwell Verification (`scripts/prove_theorem_5.py`, `data/results_t5.json`)

1. **9×9 Gell-Mann Mueller–Jones propagation (`arXiv:2301.05349`, `arXiv:2008.02720`, `arXiv:2505.16541`):** With $\lambda_0 = \sqrt{2/3}\,I_3$ and $\lambda_{1..8}$ the standard Gell-Mann matrices ($\operatorname{Tr}(\lambda_a\lambda_b) = 2\delta_{ab}$), $\Phi'(0) = J\Phi(0)J^\dagger$ propagates via $\mathcal{M}_{ab}(J) = \frac{1}{2}\operatorname{Tr}(\lambda_a J \lambda_b J^\dagger)$ with $\mathcal{M}_{00} = \frac{1}{3}\operatorname{Tr}(J^\dagger J)$ (`max_mueller9_err = 2.22e-16`). Pure 3D states keep $P_{\mathrm{3D}} = 1.000$ across all non-vanishing outputs; on isotropic unpolarized $\Phi_{\mathrm{iso}} = I_3/3$ ($P_{\mathrm{3D}}=0$), the non-Euclidean-unitary $G$-metric $x\text{–}z$ swap at $c=0.5$ raises $P_{\mathrm{3D}}$ to **`0.352738`**, `p_bright` raises it to **`0.679739`**, `s_bright` raises it to **`0.500000`** (while leaving transverse unpolarized $\operatorname{diag}(0.5,0.5,0)$ at `0.500000`), and `axial_pol_z` drives it to `1.000000`. Under exact EM duality $R_{\mathrm{dual}}(\gamma)$ on random PSD $6\times 6$ electric–magnetic polarization matrices $\mathbf{W}(0)$, both $\operatorname{Tr}(\mathbf{W})$ and $\operatorname{Im}\operatorname{Tr}(\mathbf{W}_{EH})$ are invariant to `1.42e-14`.

2. **Full-Maxwell independent-input demonstration ($\mathrm{NA}=0.85$, 5 inputs × 6 elements):**
   - `radial_pol` focuses `radial` input to exact pure longitudinal field ($\eta_z = 1.000$, $|E_z(0)| = 0.581126$) and blocks `azimuthal` input (`I_total = 7.35e-37`).
   - `c_dichroic_im` transmits `azimuthal` s-waves identically to `identity` (`|H_z| = 0.431006` unchanged) while cutting `radial` $|E_z(0)|$ from `0.581126` to `0.247804` (`0.42642x`, **`81.8%` longitudinal intensity suppression**).
   - `wire_grid_x` suppresses `lin_x` $|E_x(0)|$ to `1.96e-18` while passing `lin_y` $|E_y(0)| = 0.863468$ (vs `0.884257` identity) and transmitting `radial` longitudinal $|E_z(0)| = 0.337419$ (`eta_z = 1.000`).
   - **Off-axis Maxwell equation check** at $k\mathbf{r}_0 = (0.7, -0.5, 1.1)$ for `a_plate_hwp_im` + `circ_plus` ($\mathrm{NA}=0.85$, central finite differences): `|div E| = 8.85e-12`, `|div H| = 1.02e-11`, `|curl E - i Z H| = 1.67e-11`, `|curl (Z H) + i E| = 1.42e-11`.
   - **Collimated-limit $\mathrm{NA}^2$ convergence:** Removing the common slab phase $e^{ik_0 d n_d}$, the `c_dichroic_im` relative error vs identity scales with log–log slope **`2.0015`** across $\mathrm{NA}\in[0.02, 0.16]$ (`4.26e-4` at `NA=0.02` → `2.73e-2` at `NA=0.16`).

---

## Independent Zero-Warning ISO C++17 Cross-Check (`cpp/verify_pc1550.cpp`, `data/cpp_crosscheck.json`)

Compiled with `g++ -std=c++17 -O2 -Wall -Wextra -Werror` using zero external dependencies and 80-bit `long double` scaling-and-squaring Padé(6,6) matrix exponentiation:
- **T1** (`eta_diag_opt`, `c=0.5`, $t=\cos\theta$ 64×64 Gauss–Legendre): `1.40e-14`
- **T2** (Berreman $4\times 4$ `a_plate_hwp`, `NA=0.7`, $\phi=0.53$, air, vs 120-dps Arb): **`1.49e-15`** (`T`), **`9.32e-16`** (`R`), energy defect **`1.76e-16`**
- **T3** (24-port $G_6$ Gram across 200 groups): **`5.55e-16`**
- **T5** (Richards–Wolf + Berreman off-axis $(\mathbf{E}, Z\mathbf{H})$ at $k\mathbf{r}_0=(0.7,-0.5,1.1)$ vs SciPy float64 `expm` at $k_0 d = 349$): **`8.68e-13`** (expected float64 squaring rounding in SciPy vs 80-bit C++17)

---

## Dynamic Primary-Source Literature Audit (`scripts/audit_literature.py`, `data/audit_report.json`)

Zero hardcoded booleans (`7` `checked_by_calculation`, **`3` dynamically flagged**, `12` `manual_reading_only`):
- **`AUD-01` (FLAGGED, `arXiv:2505.16541v1` card source 3, pp. 2–3):** Eq. (11) prints $h = \frac{\operatorname{Im}\delta_{ij}}{2\omega}(\Phi_{ij}^N - \Phi_{ij}^M)$, which evaluates under Eq. (12) to `2.0 * h_Eq2` (denominator should be $4\omega$).
- **`AUD-02` / `AUD-03` (`arXiv:2505.16541v1` p. 2):** Eqs. (3)–(4) and (7)–(9) are self-consistent (`rel_err = 0.0`, `abs_err = 0.0`).
- **`AUD-04` (FLAGGED, `arXiv:2603.26485v1`, p. 2):** $b = |\cos 90.209^\circ| = 3.648\times 10^{-3}$ matches printed `3.6e-3` (`1.3%`), while naive $1/b^2 = 7.515\times 10^4$ sits `24.8%` below the approximate `~10^5` text figure.
- **`AUD-05` (FLAGGED, `arXiv:2504.05981v1`, p. 2):** Under the paper's Eqs. (1)–(3) convention, Eqs. (4)–(5) evaluate to $R(-\alpha)$ (err `0.8337` vs $R(+\alpha)$, `<1e-15` vs $R(-\alpha)$). With the printed angle $\alpha/4+\pi/2$ in Eq. (6a), both Eqs. (6a) and (6b) evaluate to $J_0(\alpha)$ and agree identically (err `<1e-15`; an earlier transcription error in `audit_literature.py` had `al/2+pi/2` and the resulting claimed Eq. (6a) error has been withdrawn).
- **`AUD-06` (`arXiv:2008.02720v2`, Sec. 5):** Trace and eigenvalue forms of $P_{\mathrm{3D}}^2$ agree identically (`0.0`).
- **`AUD-07` (`arXiv:0812.3506v2`, Eqs. (15),(29)):** Jacobian $\det \partial(k_x,k_y)/\partial(\alpha,\beta) = k_0^2 n^2 \cos\alpha\sin\alpha$ matches Eq. (15) identically (`0.0`).
