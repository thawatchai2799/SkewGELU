"""
verify_skewgelu.py -- numerical / symbolic check of every formula and constant in the SkewGELU manuscript
usage: python verify_skewgelu.py
"""
import math, sys
import numpy as np
import sympy as sp
from scipy import integrate, optimize, stats
from scipy.special import owens_t as T

phi, Phi = stats.norm.pdf, stats.norm.cdf
F = lambda x, a: Phi(x) - 2 * T(x, a)
f = lambda x, a: x * F(x, a)
fp = lambda x, a: F(x, a) + 2 * x * phi(x) * Phi(a * x)
FAILS = []


def check(cond, label, detail=""):
    ok = bool(cond); print("  [%s] %s%s" % ("ok" if ok else "FAIL", label, ("  (%s)" % detail) if detail else ""))
    if not ok: FAILS.append(label)


def Eg(g, a, s=1.0):
    return integrate.quad(lambda z: g(z, a) * phi(z / s) / s, -12 * s, 12 * s, limit=300)[0]


x = np.linspace(-8, 8, 16001)
print("Lemma 1")
check(np.max(np.abs(T(x, 1.7) - T(-x, 1.7))) == 0 and np.max(np.abs(T(x, -1.7) + T(x, 1.7))) < 1e-15, "(a) T even in h, odd in a")
check(abs(T(0, 1.7) - math.atan(1.7) / (2 * math.pi)) < 1e-14, "(b) T(0,a) = arctan(a)/2pi")
for a in (0.3, 1.0, 2.5):
    check(np.all(T(x, a) >= 0) and np.all(T(x, a) <= a * np.exp(-x ** 2 / 2) / (2 * math.pi) + 1e-15) and np.all(T(x, a) <= 0.5 * Phi(-np.abs(x)) + 1e-15),
          "(c) 0 <= T <= min(a e^-h^2/2 /2pi, Phi(-|h|)/2) at a = %g" % a)
check(np.max(np.abs(T(x, 1e6) - 0.5 * Phi(-np.abs(x)))) < 1 / (2 * math.pi * 1e6) + 1e-9, "(c) T(h,inf) = Phi(-|h|)/2 (error <= 1/(2 pi a) at a = 1e6)")
h = 1e-5; a = 0.7
check(np.max(np.abs((T(x, a + h) - T(x, a - h)) / (2 * h) - np.exp(-x ** 2 * (1 + a ** 2) / 2) / (2 * math.pi * (1 + a ** 2)))) < 1e-9, "(d) dT/da")
check(np.max(np.abs(T(x, 1) - 0.5 * Phi(x) * Phi(-x))) < 1e-15, "(e) T(h,1) = Phi(h)Phi(-h)/2")
check(np.max(np.abs(F(x, 1.3) - stats.skewnorm.cdf(x, 1.3))) < 1e-13, "F_alpha equals the skew-normal CDF (scipy)")
check(np.max(np.abs(F(-x, 1.3) - (1 - F(x, -1.3)))) < 1e-14, "F_{-a}(x) = 1 - F_a(-x)")
check(np.max(np.abs(F(x, 1) - Phi(x) ** 2)) < 1e-15 and np.max(np.abs(F(x, -1) - (2 * Phi(x) - Phi(x) ** 2))) < 1e-15, "F_1 = Phi^2, F_{-1} = 2Phi - Phi^2")

print("Theorem 2")
for a in (-2, -1, 0, 1, 2):
    hh = 1e-3
    d1 = (f(hh, a) - f(-hh, a)) / (2 * hh); d2 = (f(hh, a) - 2 * f(0, a) + f(-hh, a)) / hh ** 2
    d3 = (f(2 * hh, a) - 2 * f(hh, a) + 2 * f(-hh, a) - f(-2 * hh, a)) / (2 * hh ** 3)
    check(abs(d1 - (0.5 - math.atan(a) / math.pi)) < 1e-6 and abs(d2 - math.sqrt(2 / math.pi)) < 1e-5 and abs(d3 - 3 * a / math.pi) < 1e-3,
          "f'(0), f''(0), f'''(0) at alpha = %d" % a, "%.5f %.5f %.4f" % (d1, d2, d3))

print("Theorem 3")
finf = lambda x: x * (2 * Phi(x) - 1) * (x > 0)
for a in (50, 500):
    check(np.max(np.abs(f(x, a) - finf(x))) <= math.exp(-0.5) * (0.5 - math.atan(a) / math.pi) + 1e-12, "uniform bound |f_a - f_inf| <= e^-1/2 (1/2 - arctan(a)/pi) at a = %d" % a)
check(abs(4 * phi(0) - 2 * math.sqrt(2 / math.pi)) < 1e-15, "4 phi(0) = 2 sqrt(2/pi) = %.4f" % (4 * phi(0)))

print("Proposition 4")
for a in (0.2, 0.5, 1, 2, 10):
    sup = np.max(np.abs(2 * x * T(x, a)))
    check(sup <= min(math.exp(-0.5) * a / math.pi, 0.17000) + 1e-9, "|f_a - GELU| <= min(0.1931 a, 0.1700) at a = %g" % a, "sup = %.4f" % sup)
r = optimize.minimize_scalar(lambda t: -t * Phi(-t), bounds=(0.1, 3), method="bounded", options={"xatol": 1e-10})
check(abs(r.x - 0.75179) < 1e-4 and abs(-r.fun - 0.16997) < 1e-5, "max x Phi(-x) = 0.16997 at x = 0.75179", "%.5f at %.5f" % (-r.fun, r.x))
check(abs(r.x * phi(r.x) - Phi(-r.x)) < 1e-6, "maximiser solves Phi(-x) = x phi(x)")
check(abs(math.exp(-0.5) / math.pi - 0.19306) < 5e-6, "e^-1/2 / pi = 0.19306")
for a in (-2, 0.5, 3):
    xn = x[x < 0]; xp = x[x > 0]
    check(np.all(np.abs(f(xn, a)) <= 2 * np.abs(xn) * Phi(xn) + 1e-15) and np.all(np.abs(xp - f(xp, a)) <= 2 * xp * Phi(-xp) + 1e-13), "tail bounds at a = %g" % a)
# Lipschitz numbers
for a, L in ((0, 1.1289), (1, 1.2335), (-1, 1.0544), (2, 1.2569)):
    v = np.max(np.abs(fp(x, a))); check(abs(v - L) < 2e-4, "sup|f'| = %.4f at alpha = %d" % (L, a), "%.4f" % v)
lim = 2 * Phi(math.sqrt(2)) - 1 + 2 * math.sqrt(2) * phi(math.sqrt(2))
check(abs(lim - 1.2578) < 2e-4 and abs(np.max(np.abs(fp(x, 1e6))) - lim) < 1e-5, "sup|f'| -> 1.258 as alpha -> +inf", "%.4f" % lim)
check(abs(np.max(np.abs(fp(x, -1e6))) - 1.0) < 1e-5, "sup|f'| -> 1 as alpha -> -inf")
check(np.max(np.abs(fp(x, -1.3) - (1 - fp(-x, 1.3)))) < 1e-14, "mirror relation f'_{-a}(x) = 1 - f'_a(-x)")
check(np.max(np.abs(f(x, -1.3) - (x + f(-x, 1.3)))) < 1e-14, "mirror relation f_{-a}(x) = x + f_a(-x)")

print("Theorem 5")
for s in (0.5, 1.0, 2.0):
    vals = [Eg(f, a, s) for a in (-2, -1, 0, 1, 2)]
    check(max(vals) - min(vals) < 1e-9 and abs(vals[2] - s ** 2 / math.sqrt(2 * math.pi * (1 + s ** 2))) < 1e-9, "E[f_a(z)] independent of alpha and = s^2/sqrt(2pi(1+s^2)) at sigma = %g" % s, "%.6f" % vals[2])
check(abs(1 / (2 * math.sqrt(math.pi)) - 0.28209) < 5e-6, "1/(2 sqrt(pi)) = 0.28209")

print("Theorem 6")
odd = lambda a: 0.5 * (f(x, a) - f(-x, a)); even = lambda a: 0.5 * (f(x, a) + f(-x, a))
check(np.max(np.abs(odd(1.3) - (0.5 * x - 2 * x * T(x, 1.3)))) < 1e-14, "odd part = x/2 - 2 x T(x,a)")
check(np.max(np.abs(even(1.3) - even(0))) < 1e-14 and np.max(np.abs(even(-2) - even(0))) < 1e-14, "even part identical to GELU's for every alpha")
lo = 4 * Eg(lambda z, a: z ** 2 * T(z, a) ** 2, 1.0) - 4 * Eg(lambda z, a: z ** 2 * T(z, a), 1.0) ** 2
check(lo > 0, "L2 lower bound 4E[z^2 T^2] - 4(E[z^2 T])^2/sigma^2 > 0 at alpha = 1, sigma = 1", "%.5f" % lo)

print("Theorem 7 and Table 2")
xm = x[np.abs(x) < 5]
check(np.all((F(xm, 0.7 + h) - F(xm, 0.7 - h)) / (2 * h) < 0), "dF/dalpha < 0 (checked on |x| < 5, where it is above rounding)")
tab = {-2: (-0.777, 0.335), -1: (-0.818, 0.303), -0.5: (-0.821, 0.253), 0: (-0.752, 0.170), 0.5: (-0.600, 0.092), 1: (-0.452, 0.048), 2: (-0.278, 0.017)}
prev = None
for a, (xs_, d_) in tab.items():
    r = optimize.minimize_scalar(lambda t: f(t, a), bounds=(-6, -1e-9), method="bounded")
    check(abs(r.x - xs_) < 1.5e-3 and abs(-r.fun - d_) < 1e-3, "Table 2 row alpha = %g: x* = %.3f, d = %.3f" % (a, r.x, -r.fun))
    check(abs(fp(r.x, a)) < 1e-5, "   minimiser solves F + 2 x phi Phi(a x) = 0")
    if prev is not None: check(-r.fun < prev, "   depth decreasing in alpha")
    prev = -r.fun
r = optimize.minimize_scalar(lambda t: 2 * t * Phi(t), bounds=(-6, 0), method="bounded", options={"xatol": 1e-10})
check(abs(-r.fun - 0.33994) < 1e-5 and abs(r.x + 0.75179) < 1e-4, "d(-inf) = 0.33994 at x = -0.75179")

print("Theorem 8 and Table 3")
tab2 = {-2: (0.718, 0.588, 0.582, 0.528, 1.72, 1.90), -1: (0.667, 0.575, 0.553, 0.510, 1.81, 1.96), 0: (0.500, 0.500, 0.456, 0.425, 2.19, 2.35),
        1: (0.333, 0.425, 0.403, 0.360, 2.48, 2.78), 2: (0.282, 0.412, 0.406, 0.352, 2.46, 2.84)}
for s in (0.6, 1.0, 1.7):
    for a in (-2, -1, 0, 1, 2):
        K = 1 + s ** 2 * (1 + a ** 2)
        EF = 0.5 - math.atan(a / math.sqrt(K)) / math.pi
        Efp = EF + s ** 2 * a / (math.pi * (1 + s ** 2) * math.sqrt(K))
        check(abs(Eg(F, a, s) - EF) < 1e-9 and abs(Eg(fp, a, s) - Efp) < 1e-9, "(a),(b) closed forms at sigma = %g, alpha = %d" % (s, a))
        if s == 1.0:
            g1 = Eg(lambda z, a: fp(z, a) ** 2, a); v1 = Eg(lambda z, a: f(z, a) ** 2, a)
            t = tab2[a]
            check(abs(EF - t[0]) < 6e-4 and abs(Efp - t[1]) < 6e-4 and abs(g1 - t[2]) < 6e-4 and abs(v1 - t[3]) < 6e-4 and abs(1 / g1 - t[4]) < 6e-3 and abs(1 / v1 - t[5]) < 6e-3,
                  "Table 3 row alpha = %d" % a, "%.3f %.3f %.3f %.3f %.2f %.2f" % (EF, Efp, g1, v1, 1 / g1, 1 / v1))
check(abs(0.40311 / 0.45585 - 0.884) < 1e-3 and 0.884 ** 200 < 1e-10, "gain ratio 0.88 per layer, 0.88^200 ~ 1e-11")
for a in (-1, 1):
    g_small = Eg(lambda z, a: fp(z, a) ** 2, a, 0.01); check(abs(g_small - (0.5 - math.atan(a) / math.pi) ** 2) < 2e-3, "(d) small-sigma limit of E[f'^2] at alpha = %d" % a)
    g_big = Eg(lambda z, a: fp(z, a) ** 2, a, 40.0); v_big = Eg(lambda z, a: f(z, a) ** 2, a, 40.0) / 1600
    check(abs(g_big - 0.5) < 0.02 and abs(v_big - 0.5) < 0.02, "large-q limit 1/2 of g and v at alpha = %d" % a, "%.3f %.3f" % (g_big, v_big))
# E[T] closed form symbolic check of the antiderivative
t, s_, a_ = sp.symbols("t sigma alpha", positive=True)
anti = sp.atan(t / sp.sqrt(1 + s_ ** 2 * (1 + t ** 2)))
check(sp.simplify(sp.diff(anti, t) - 1 / ((1 + t ** 2) * sp.sqrt(1 + s_ ** 2 * (1 + t ** 2)))) == 0, "antiderivative in the proof of Theorem 8(a) (symbolic)")

print("Proposition 9 and Appendix A")
a = 0.7
check(np.max(np.abs((f(x, a + h) - f(x, a - h)) / (2 * h) + x * np.exp(-x ** 2 * (1 + a ** 2) / 2) / (math.pi * (1 + a ** 2)))) < 1e-9, "df/dalpha closed form")
check(np.max(np.abs(x * np.exp(-x ** 2 * (1 + a ** 2) / 2) / (math.pi * (1 + a ** 2)))) <= math.exp(-0.5) / (math.pi * (1 + a ** 2) ** 1.5) + 1e-12, "bound e^-1/2/(pi(1+a^2)^3/2)")
X = sp.symbols("x", real=True); PH = sp.exp(-X ** 2 / 2) / sp.sqrt(2 * sp.pi); PHI = (1 + sp.erf(X / sp.sqrt(2))) / 2
g1s = X * PHI ** 2
check(sp.simplify(sp.diff(g1s, X) - (PHI ** 2 + 2 * X * PH * PHI)) == 0, "(A1) SkewGELU_1'")
check(sp.simplify(sp.diff(g1s, X, 2) - (4 * PH * PHI + 2 * X * PH ** 2 - 2 * X ** 2 * PH * PHI)) == 0, "(A1) SkewGELU_1''")
gm = X * PHI * (2 - PHI)
check(sp.simplify(sp.diff(gm, X) - (PHI * (2 - PHI) + 2 * X * PH * (1 - PHI))) == 0, "(A2) SkewGELU_{-1}'")
print()
print("verify_skewgelu.py: %d check(s) failed" % len(FAILS) if FAILS else "verify_skewgelu.py: all checks passed")
sys.exit(1 if FAILS else 0)
