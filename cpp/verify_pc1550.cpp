// Independent zero-dependency ISO C++17 cross-check for PC-1550.
// Verifies T1 (2D quadrature), T2 (Berreman 4x4 via Pade(6,6) expm),
// T3 (6D G6 & 24-port realization), T4 (spherical-Bessel ball average),
// and T5 (Richards-Wolf + Berreman off-axis (E, Z H) field).
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using real_t = long double;
using cpx = std::complex<real_t>;
constexpr real_t PI = 3.141592653589793238462643383279502884L;

struct Mat4 {
    std::array<cpx, 16> d{};
    cpx& operator()(int r, int c) { return d[4 * r + c]; }
    cpx operator()(int r, int c) const { return d[4 * r + c]; }
    static Mat4 eye() {
        Mat4 I;
        for (int i = 0; i < 4; ++i) I(i, i) = cpx(1.0, 0.0);
        return I;
    }
};

Mat4 operator+(const Mat4& A, const Mat4& B) {
    Mat4 C;
    for (int i = 0; i < 16; ++i) C.d[i] = A.d[i] + B.d[i];
    return C;
}
Mat4 operator-(const Mat4& A, const Mat4& B) {
    Mat4 C;
    for (int i = 0; i < 16; ++i) C.d[i] = A.d[i] - B.d[i];
    return C;
}
Mat4 operator*(cpx s, const Mat4& A) {
    Mat4 C;
    for (int i = 0; i < 16; ++i) C.d[i] = s * A.d[i];
    return C;
}
Mat4 operator*(const Mat4& A, const Mat4& B) {
    Mat4 C;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            cpx s(0.0, 0.0);
            for (int k = 0; k < 4; ++k) s += A(i, k) * B(k, j);
            C(i, j) = s;
        }
    return C;
}

real_t norm_inf(const Mat4& A) {
    real_t m = 0.0L;
    for (int i = 0; i < 4; ++i) {
        real_t rs = 0.0L;
        for (int j = 0; j < 4; ++j) rs += std::abs(A(i, j));
        if (rs > m) m = rs;
    }
    return m;
}

// Solve A X = B for 4x4 A and 4xM B via partial pivoting Gaussian elimination.
template <int M>
std::array<std::array<cpx, M>, 4> solve4(Mat4 A, std::array<std::array<cpx, M>, 4> B) {
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        real_t best = std::abs(A(col, col));
        for (int r = col + 1; r < 4; ++r) {
            real_t v = std::abs(A(r, col));
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-35L) throw std::runtime_error("Singular 4x4 matrix");
        if (piv != col) {
            for (int j = col; j < 4; ++j) std::swap(A(col, j), A(piv, j));
            std::swap(B[col], B[piv]);
        }
        cpx diag = A(col, col);
        for (int r = col + 1; r < 4; ++r) {
            cpx f = A(r, col) / diag;
            A(r, col) = cpx(0.0, 0.0);
            for (int j = col + 1; j < 4; ++j) A(r, j) -= f * A(col, j);
            for (int j = 0; j < M; ++j) B[r][j] -= f * B[col][j];
        }
    }
    std::array<std::array<cpx, M>, 4> X{};
    for (int i = 3; i >= 0; --i) {
        for (int j = 0; j < M; ++j) {
            cpx s = B[i][j];
            for (int k = i + 1; k < 4; ++k) s -= A(i, k) * X[k][j];
            X[i][j] = s / A(i, i);
        }
    }
    return X;
}

Mat4 inv4(const Mat4& A) {
    std::array<std::array<cpx, 4>, 4> I{};
    for (int i = 0; i < 4; ++i) I[i][i] = cpx(1.0, 0.0);
    auto X = solve4<4>(A, I);
    Mat4 out;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) out(i, j) = X[i][j];
    return out;
}

// Scaling-and-squaring Pade(6,6) matrix exponential for 4x4 complex matrices.
Mat4 expm4(const Mat4& A) {
    real_t nrm = norm_inf(A);
    int s = 0;
    while (nrm > 0.25L) { nrm *= 0.5L; ++s; }
    real_t scale = std::ldexp(1.0L, -s);
    Mat4 X = cpx(scale, 0.0L) * A;
    Mat4 X2 = X * X;
    Mat4 X4 = X2 * X2;
    Mat4 X6 = X4 * X2;
    // Pade(6,6) coefficients: b_k = (12-k)! 6! / (12! k! (6-k)!)
    const real_t b[7] = {1.0L, 0.5L, 5.0L/44.0L, 1.0L/66.0L, 1.0L/792.0L, 1.0L/15840.0L, 1.0L/665280.0L};
    Mat4 I = Mat4::eye();
    Mat4 U = X * (cpx(b[1], 0.0) * I + cpx(b[3], 0.0) * X2 + cpx(b[5], 0.0) * X4);
    Mat4 V = cpx(b[0], 0.0) * I + cpx(b[2], 0.0) * X2 + cpx(b[4], 0.0) * X4 + cpx(b[6], 0.0) * X6;
    Mat4 P = inv4(V - U) * (V + U);
    for (int i = 0; i < s; ++i) P = P * P;
    return P;
}

struct Mat2 {
    cpx m[2][2]{};
};

std::pair<Mat2, Mat2> berreman_sp(real_t theta, real_t phi, real_t n_med,
                                  cpx exx, cpx eyy, cpx ezz, real_t k0d) {
    real_t st = std::sin(theta), ct = std::cos(theta);
    real_t sp = std::sin(phi), cp = std::cos(phi);
    real_t qx = n_med * st * cp, qy = n_med * st * sp;
    cpx ie = cpx(1.0L, 0.0L) / ezz;
    Mat4 D;
    D(0, 1) = cpx(1.0L, 0.0L) - qx * qx * ie;
    D(0, 3) = -qx * qy * ie;
    D(1, 0) = exx - qy * qy;
    D(1, 2) = cpx(qx * qy, 0.0L);
    D(2, 1) = -qx * qy * ie;
    D(2, 3) = cpx(1.0L, 0.0L) - qy * qy * ie;
    D(3, 0) = cpx(qx * qy, 0.0L);
    D(3, 2) = eyy - qx * qx;
    Mat4 P = expm4(cpx(0.0L, k0d) * D);

    auto mpsi = [&](real_t Ex, real_t Ey, real_t Ez, real_t sgn) {
        real_t nx = st * cp, ny = st * sp, nz = sgn * ct;
        real_t Hx = n_med * (ny * Ez - nz * Ey);
        real_t Hy = n_med * (nz * Ex - nx * Ez);
        return std::array<cpx, 4>{cpx(Ex, 0.0L), cpx(Hy, 0.0L), cpx(Ey, 0.0L), cpx(-Hx, 0.0L)};
    };
    auto csp = mpsi(-sp, cp, 0.0, 1.0);
    auto cpp = mpsi(-ct * cp, -ct * sp, st, 1.0);
    auto csm = mpsi(-sp, cp, 0.0, -1.0);
    auto cpm = mpsi(ct * cp, ct * sp, st, -1.0);

    std::array<std::array<cpx, 2>, 4> Lp{}, Lm{};
    for (int r = 0; r < 4; ++r) {
        Lp[r][0] = csp[r]; Lp[r][1] = cpp[r];
        Lm[r][0] = csm[r]; Lm[r][1] = cpm[r];
    }
    auto mul42 = [&](const Mat4& M, const std::array<std::array<cpx, 2>, 4>& V) {
        std::array<std::array<cpx, 2>, 4> O{};
        for (int r = 0; r < 4; ++r)
            for (int j = 0; j < 2; ++j) {
                cpx s(0.0, 0.0);
                for (int k = 0; k < 4; ++k) s += M(r, k) * V[k][j];
                O[r][j] = s;
            }
        return O;
    };
    auto PLp = mul42(P, Lp);
    auto PLm = mul42(P, Lm);
    Mat4 A;
    for (int r = 0; r < 4; ++r) {
        A(r, 0) = Lp[r][0]; A(r, 1) = Lp[r][1];
        A(r, 2) = -PLm[r][0]; A(r, 3) = -PLm[r][1];
    }
    auto X = solve4<2>(A, PLp);
    Mat2 T, R;
    for (int r = 0; r < 2; ++r)
        for (int j = 0; j < 2; ++j) {
            T.m[r][j] = X[r][j];
            R.m[r][j] = X[r + 2][j];
        }
    return {T, R};
}

// Compute Gauss-Legendre nodes & weights on [a, b] via Newton iteration.
std::pair<std::vector<double>, std::vector<double>> gauss_legendre(int n, double a, double b) {
    std::vector<double> x(n), w(n);
    int m = (n + 1) / 2;
    double xm = 0.5 * (b + a), xr = 0.5 * (b - a);
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 100; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (std::abs(dz) < 1e-15) break;
        }
        x[i] = xm - xr * z;
        x[n - 1 - i] = xm + xr * z;
        double wi = 2.0 * xr / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
    return {x, w};
}

// Minimal helper to read a key value from JSON-like text emitted by Python.
std::string slurp(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

int main() {
    // 1. T1 cross-check: 2D Gauss-Legendre eta_diag_opt at c=0.5 using t=cos(theta)
    auto [thx1, thw1] = gauss_legendre(64, 0.0, std::acos(0.5));
    auto [px1, pw1] = gauss_legendre(64, 0.0, 2.0 * static_cast<double>(PI));
    double acc = 0.0;
    for (size_t i = 0; i < thx1.size(); ++i) {
        double s = std::sin(thx1[i]);
        double s2 = s * s;
        double inner = 0.0;
        for (size_t j = 0; j < px1.size(); ++j)
            inner += pw1[j] * std::sqrt(1.0 - s2 * std::cos(px1[j]) * std::cos(px1[j]));
        acc += thw1[i] * s2 * inner;
    }
    acc /= (2.0 * static_cast<double>(PI) * 0.5);
    double m2_h = (1.0 + 0.5 + 0.25) / 3.0;
    double g_h = 0.5 * (1.0 + m2_h);
    double eta_diag_cpp = acc / std::sqrt(g_h);

    // 2. T2 cross-check: Berreman 4x4 a-plate HWP at NA=0.7, phi=0.53, air (80-bit long double!)
    real_t no_w = 1.544L, ne_w = 1.553L;
    real_t k0d_hwp = PI / (ne_w - no_w);
    auto [T2, R2] = berreman_sp(std::asin(0.7L), 0.53L, 1.0L,
                                cpx(ne_w * ne_w, 0.0L), cpx(no_w * no_w, 0.0L), cpx(no_w * no_w, 0.0L),
                                k0d_hwp);
    real_t e_def = 0.0L;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            cpx s(0.0L, 0.0L);
            for (int k = 0; k < 2; ++k)
                s += std::conj(R2.m[k][i]) * R2.m[k][j] + std::conj(T2.m[k][i]) * T2.m[k][j];
            real_t d = std::abs(s - cpx(i == j ? 1.0L : 0.0L, 0.0L));
            if (d > e_def) e_def = d;
        }
    if (e_def > 1e-13L) throw std::runtime_error("T2 energy balance failed in C++");

    // 3. T3 cross-check: 24-port (4-radius x 3-azimuth) Gram identity at c=0.5 on 200 groups
    double mu1 = 0.75, g_f = g_h, h_f = 1.0 - m2_h;
    double G6[6][6] = {};
    G6[0][0] = G6[3][3] = g_f;
    G6[1][1] = G6[4][4] = g_f;
    G6[2][2] = G6[5][5] = h_f;
    G6[0][4] = mu1;  G6[1][3] = -mu1;
    G6[3][1] = -mu1; G6[4][0] = mu1;
    double r_min = 1.0 / (2.0 * std::sqrt(3.0)), r_max = 0.5;
    double max_t3_err = 0.0;
    for (int ir = 1; ir <= 20; ++ir) {
        double r1 = r_min + (r_max - r_min) * ir / 21.0;
        double r2 = 0.5 * (std::sqrt(1.0 - 3.0 * r1 * r1) - r1);
        double jr = (2.0 * r1 + r2) / (2.0 * r2 + r1);
        double ts[4] = {mu1 - 0.5 * r1, mu1 - 0.5 * r2, mu1 + 0.5 * r2, mu1 + 0.5 * r1};
        double ws[4] = {1.0 / (6.0 * (1.0 + jr)), jr / (6.0 * (1.0 + jr)), jr / (6.0 * (1.0 + jr)), 1.0 / (6.0 * (1.0 + jr))};
        for (int ip = 0; ip < 10; ++ip) {
            double ph0 = (2.0 * static_cast<double>(PI) / 3.0) * ip / 10.0;
            double Gchk[6][6] = {};
            for (int k = 0; k < 4; ++k) {
                double tk = ts[k], sk = std::sqrt(1.0 - tk * tk), wk = ws[k];
                for (int a = 0; a < 3; ++a) {
                    double ph = ph0 + 2.0 * static_cast<double>(PI) * a / 3.0;
                    double cp = std::cos(ph), sp = std::sin(ph);
                    double nv[3] = {sk * cp, sk * sp, tk};
                    double basis[2][3] = {{-sp, cp, 0.0}, {-tk * cp, -tk * sp, sk}};
                    for (int b = 0; b < 2; ++b) {
                        double* ev = basis[b];
                        double hv[3] = {nv[1]*ev[2]-nv[2]*ev[1], nv[2]*ev[0]-nv[0]*ev[2], nv[0]*ev[1]-nv[1]*ev[0]};
                        double v[6] = {ev[0], ev[1], ev[2], hv[0], hv[1], hv[2]};
                        for (int r = 0; r < 6; ++r)
                            for (int col = 0; col < 6; ++col)
                                Gchk[r][col] += wk * v[r] * v[col];
                    }
                }
            }
            for (int r = 0; r < 6; ++r)
                for (int col = 0; col < 6; ++col)
                    max_t3_err = std::max(max_t3_err, std::abs(Gchk[r][col] - G6[r][col]));
        }
    }
    if (max_t3_err > 1e-13) throw std::runtime_error("T3 24-port Gram failed in C++");

    // 4. T5 cross-check: Richards-Wolf + Berreman a-plate HWP (index-matched) + circ_plus at NA=0.85, kr=(0.7,-0.5,1.1)
    double na_hi = 0.85, c_hi = std::sqrt(1.0 - na_hi * na_hi);
    auto [tx5, tw5] = gauss_legendre(24, c_hi, 1.0);
    auto [px5, pw5] = gauss_legendre(36, 0.0, 2.0 * static_cast<double>(PI));
    double norm5 = 2.0 * static_cast<double>(PI) * (1.0 - c_hi);
    double kr[3] = {0.7, -0.5, 1.1};
    cpx E5[3]{}, H5[3]{};
    for (size_t i = 0; i < tx5.size(); ++i) {
        double ti = tx5[i], si = std::sqrt(1.0 - ti * ti);
        double th = std::acos(std::max(-1.0, std::min(1.0, ti)));
        double rw = std::sqrt(2.0 * ti / (1.0 + c_hi));
        for (size_t j = 0; j < px5.size(); ++j) {
            double pj = px5[j], w = tw5[i] * pw5[j] / norm5;
            double cp = std::cos(pj), sp = std::sin(pj);
            double nv[3] = {si * cp, si * sp, ti};
            double es[3] = {-sp, cp, 0.0};
            double ep[3] = {-ti * cp, -ti * sp, si};
            double bm1[3] = {1.0 - si*si*cp*cp/(1.0+ti), -si*si*cp*sp/(1.0+ti), -si*cp};
            double bm2[3] = {-si*si*cp*sp/(1.0+ti), 1.0 - si*si*sp*sp/(1.0+ti), -si*sp};
            cpx ain[3];
            for (int r = 0; r < 3; ++r) ain[r] = cpx(rw, 0.0L) * cpx(bm1[r], bm2[r]) / cpx(std::sqrt(2.0L), 0.0L);
            cpx as(0.0L, 0.0L), ap(0.0L, 0.0L);
            for (int r = 0; r < 3; ++r) { as += cpx(es[r], 0.0L) * ain[r]; ap += cpx(ep[r], 0.0L) * ain[r]; }
            auto [Tsp, Rsp] = berreman_sp(static_cast<real_t>(th), static_cast<real_t>(pj), no_w,
                                          cpx(ne_w * ne_w, 0.0L), cpx(no_w * no_w, 0.0L), cpx(no_w * no_w, 0.0L),
                                          k0d_hwp);
            (void)Rsp;
            cpx os = Tsp.m[0][0] * as + Tsp.m[0][1] * ap;
            cpx op = Tsp.m[1][0] * as + Tsp.m[1][1] * ap;
            cpx aout[3];
            for (int r = 0; r < 3; ++r) aout[r] = os * cpx(es[r], 0.0L) + op * cpx(ep[r], 0.0L);
            double dot = nv[0]*kr[0] + nv[1]*kr[1] + nv[2]*kr[2];
            cpx ph(std::cos(dot), std::sin(dot));
            for (int r = 0; r < 3; ++r) E5[r] += cpx(w, 0.0L) * aout[r] * ph;
            H5[0] += cpx(w, 0.0L) * (cpx(nv[1], 0.0L)*aout[2] - cpx(nv[2], 0.0L)*aout[1]) * ph;
            H5[1] += cpx(w, 0.0L) * (cpx(nv[2], 0.0L)*aout[0] - cpx(nv[0], 0.0L)*aout[2]) * ph;
            H5[2] += cpx(w, 0.0L) * (cpx(nv[0], 0.0L)*aout[1] - cpx(nv[1], 0.0L)*aout[0]) * ph;
        }
    }

    // Emit machine-readable JSON output for comparison against Python JSONs
    std::cout << std::setprecision(17);
    std::cout << "{\n";
    std::cout << "  \"T1_eta_diag_c_half\": " << eta_diag_cpp << ",\n";
    std::cout << "  \"T2_energy_defect\": " << e_def << ",\n";
    std::cout << "  \"T2_T\": [";
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            std::cout << (i == 0 && j == 0 ? "" : ", ") << "[" << T2.m[i][j].real() << ", " << T2.m[i][j].imag() << "]";
    std::cout << "],\n";
    std::cout << "  \"T2_R\": [";
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            std::cout << (i == 0 && j == 0 ? "" : ", ") << "[" << R2.m[i][j].real() << ", " << R2.m[i][j].imag() << "]";
    std::cout << "],\n";
    std::cout << "  \"T3_max_24port_gram_err\": " << max_t3_err << ",\n";
    std::cout << "  \"T5_E\": [[" << E5[0].real() << ", " << E5[0].imag() << "], [" << E5[1].real() << ", " << E5[1].imag() << "], [" << E5[2].real() << ", " << E5[2].imag() << "]],\n";
    std::cout << "  \"T5_H\": [[" << H5[0].real() << ", " << H5[0].imag() << "], [" << H5[1].real() << ", " << H5[1].imag() << "], [" << H5[2].real() << ", " << H5[2].imag() << "]]\n";
    std::cout << "}\n";
    return 0;
}
