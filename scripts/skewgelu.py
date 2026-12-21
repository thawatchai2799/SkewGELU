"""
skewgelu.py -- the skew-normal gated unit SkewGELU_alpha(x) = x * F_alpha(x) and the helpers shared by every script

  F_alpha(x) = Phi(x) - 2 T(x, alpha)          (Owen's T function; Azzalini skew-normal CDF with shape alpha)
  alpha = 0   : GELU
  alpha = +1  : gate Phi(x)^2          (CDF of the maximum of two independent standard normals)
  alpha = -1  : gate 2 Phi(x) - Phi(x)^2  (CDF of the minimum)
  other alpha : T(x, alpha) by a 24-point Gauss-Legendre quadrature of its integral representation,
                T(h, a) = (a / 2 pi) int_0^1 exp(-h^2 (1 + a^2 u^2) / 2) / (1 + a^2 u^2) du,
                differentiable in x and in alpha by autograd (relative error < 1e-7 for |alpha| <= 4, |x| <= 8)
  learnable alpha: one parameter per module, initialised at the given alpha (default 0 = GELU)

  Activation names accepted by every script (make_activation):
      gelu                 alpha = 0
      skewgelu_<alpha>        e.g. skewgelu_1, skewgelu_-1, skewgelu_0.5, skewgelu_-2
      skewgelu_learn          learnable alpha, initialised at 0;  skewgelu_learn_<alpha0> to initialise elsewhere
      relu
  ASCII-only source.
"""
import math, re
import numpy as np
import torch
import torch.nn as nn

_SQRT2 = math.sqrt(2.0)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)
_GL_U = torch.tensor(0.5 * (_GL_X + 1.0), dtype=torch.float64)      # nodes on [0, 1]
_GL_W = torch.tensor(0.5 * _GL_W, dtype=torch.float64)


def Phi(x):
    return 0.5 * (1.0 + torch.erf(x / _SQRT2))


def phi(x):
    return torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def owens_t(h, a):
    """Owen's T(h, a) for a tensor h and a float or 0-dim tensor a, by Gauss-Legendre quadrature in u = t / a."""
    u = _GL_U.to(h.device, h.dtype); w = _GL_W.to(h.device, h.dtype)
    a2u2 = (a * a) * (u * u)                                              # (24,)
    h2 = (h * h).unsqueeze(-1)                                            # (..., 1)
    integrand = torch.exp(-0.5 * h2 * (1.0 + a2u2)) / (1.0 + a2u2)        # (..., 24)
    return (a / (2.0 * math.pi)) * (integrand * w).sum(-1)


def skew_normal_cdf(x, alpha):
    """F_alpha(x) = Phi(x) - 2 T(x, alpha); exact closed forms at alpha = 0, +1, -1 (float alpha only)."""
    if not torch.is_tensor(alpha):
        if alpha == 0.0:
            return Phi(x)
        if alpha == 1.0:
            p = Phi(x); return p * p
        if alpha == -1.0:
            p = Phi(x); return p * (2.0 - p)
    return Phi(x) - 2.0 * owens_t(x, alpha)


class SkewGELU(nn.Module):
    """SkewGELU_alpha(x) = x * F_alpha(x).  alpha float (fixed) or learnable (one parameter per module)."""

    def __init__(self, alpha=0.0, learnable=False):
        super().__init__()
        self.learnable = bool(learnable)
        if self.learnable:
            self.alpha_param = nn.Parameter(torch.tensor(float(alpha)))
            self.alpha = None
        else:
            self.alpha = float(alpha)

    def current_alpha(self):
        return self.alpha_param if self.learnable else self.alpha

    def alpha_value(self):
        a = self.current_alpha()
        return float(a.item()) if torch.is_tensor(a) else float(a)

    def forward(self, x):
        return x * skew_normal_cdf(x, self.current_alpha())

    def extra_repr(self):
        return "alpha=%s%s" % ("%.4g" % self.alpha_value(), " (learnable)" if self.learnable else "")


_RE = re.compile(r"^skewgelu_(learn)?(?:_?(-?\d*\.?\d+))?$")


def parse_name(name):
    name = name.lower().strip()
    if name == "gelu":
        return ("skewgelu", 0.0, False)
    if name == "relu":
        return ("relu", None, False)
    m = _RE.match(name)
    if not m or (m.group(1) is None and m.group(2) is None):
        raise ValueError("unknown activation name: %r (expected gelu, relu, skewgelu_<alpha>, skewgelu_learn[_<alpha0>])" % name)
    learn = m.group(1) is not None
    alpha = float(m.group(2)) if m.group(2) is not None else 0.0
    return ("skewgelu", alpha, learn)


def make_activation(name):
    kind, alpha, learn = parse_name(name)
    if kind == "relu":
        return nn.ReLU()
    return SkewGELU(alpha=alpha, learnable=learn)


def pretty_name(name):
    kind, alpha, learn = parse_name(name)
    if kind == "relu":
        return "ReLU"
    if learn:
        return "SkewGELU (learnable alpha, init %g)" % alpha
    if alpha == 0.0:
        return "GELU (alpha = 0)"
    return "SkewGELU alpha = %g" % alpha


ACT_TYPES = (SkewGELU, nn.ReLU, nn.GELU)


def activation_modules(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, ACT_TYPES)]


def learnable_alphas(model):
    return {n: m.alpha_value() for n, m in activation_modules(model) if isinstance(m, SkewGELU) and m.learnable}


def no_decay_param_ids(model):
    return {id(m.alpha_param) for _, m in activation_modules(model) if isinstance(m, SkewGELU) and m.learnable}


class ActivationStats:
    """Per activation layer, over the forward passes made inside the context: mean, variance and skewness of
    the pre-activations z, mean of the activations f(z) and mean of f'(z) (autograd), for Theorems 5 and 8."""

    def __init__(self, model):
        self.model = model; self.mods = activation_modules(model); self.handles = []
        self.acc = {n: dict(n=0, s1=0.0, s2=0.0, s3=0.0, f=0.0, fp=0.0) for n, _ in self.mods}

    def _hook(self, name, mod):
        def fn(module, inputs):
            z = inputs[0].detach().reshape(-1).double()
            c = self.acc[name]; c["n"] += z.numel()
            c["s1"] += z.sum().item(); c["s2"] += (z * z).sum().item(); c["s3"] += (z ** 3).sum().item()
            with torch.enable_grad():
                zz = z.clone().requires_grad_(True)
                y = module.forward(zz.to(inputs[0].dtype)).double()
                g = torch.autograd.grad(y.sum(), zz)[0]
            c["f"] += y.sum().item(); c["fp"] += g.sum().item()
        return fn

    def __enter__(self):
        for n, m in self.mods:
            self.handles.append(m.register_forward_pre_hook(self._hook(n, m)))
        return self

    def __exit__(self, *exc):
        for h in self.handles: h.remove()
        self.handles = []; return False

    def rows(self, extra=None):
        out = []
        for li, (n, m) in enumerate(self.mods):
            c = self.acc[n]; N = max(c["n"], 1); m1 = c["s1"] / N; var = c["s2"] / N - m1 ** 2
            m3 = c["s3"] / N - 3 * m1 * c["s2"] / N + 2 * m1 ** 3
            row = dict(extra or {}); row.update(layer=li + 1, module=n, n=c["n"], alpha=m.alpha_value() if isinstance(m, SkewGELU) else "",
                                                 preact_mean=m1, preact_var=var, preact_skew=m3 / max(var, 1e-12) ** 1.5,
                                                 act_mean=c["f"] / N, deriv_mean=c["fp"] / N)
            out.append(row)
        return out


# ---------------------------------------------------------------------------------------------- Gaussian averages (numpy)
def gauss_averages(alpha, q=1.0, n=200):
    """(v, g) = (E[f(sqrt(q) z)^2] / q, E[f'(sqrt(q) z)^2]) for z ~ N(0, 1), by Gauss-Hermite quadrature; scipy owens_t."""
    from scipy.special import owens_t as T_sp, erf as erf_sp
    xh, wh = np.polynomial.hermite_e.hermegauss(n)        # weight exp(-x^2/2)
    wh = wh / math.sqrt(2.0 * math.pi)
    s = math.sqrt(q); z = s * xh
    Ph = 0.5 * (1.0 + erf_sp(z / _SQRT2)); ph = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Fz = Ph - 2.0 * T_sp(z, alpha)
    fz = z * Fz; fpz = Fz + 2.0 * z * ph * (0.5 * (1.0 + erf_sp(alpha * z / _SQRT2)))
    return float((wh * fz * fz).sum() / q), float((wh * fpz * fpz).sum())


def _selfcheck():
    from scipy.special import owens_t as T_sp
    from scipy import stats
    x = torch.linspace(-8, 8, 3201, dtype=torch.float64)
    for a in (-4.0, -2.0, -0.5, 0.3, 1.0, 2.0, 4.0):
        err = (owens_t(x, a).numpy() - T_sp(x.numpy(), a)); assert np.max(np.abs(err)) < 1e-9, (a, np.max(np.abs(err)))
        err = skew_normal_cdf(x, a).numpy() - stats.skewnorm.cdf(x.numpy(), a); assert np.max(np.abs(err)) < 1e-9, a
    # closed forms agree with the quadrature path
    for a in (1.0, -1.0, 0.0):
        assert (skew_normal_cdf(x, a) - skew_normal_cdf(x, torch.tensor(a, dtype=torch.float64))).abs().max() < 1e-9
    # gradient in x (autograd) equals F + 2 x phi Phi(alpha x); gradient in alpha equals Proposition 9
    a = 0.7; xx = x.clone().requires_grad_(True); at = torch.tensor(a, dtype=torch.float64, requires_grad=True)
    y = xx * skew_normal_cdf(xx, at); gx, ga = torch.autograd.grad(y.sum(), (xx, at))
    xn = x.numpy(); fp_ref = stats.skewnorm.cdf(xn, a) + 2 * xn * stats.norm.pdf(xn) * stats.norm.cdf(a * xn)
    assert np.max(np.abs(gx.numpy() - fp_ref)) < 1e-8
    ga_ref = (-xn * np.exp(-xn ** 2 * (1 + a ** 2) / 2) / (math.pi * (1 + a ** 2))).sum()
    assert abs(ga.item() - ga_ref) < 1e-8
    # names
    assert parse_name("skewgelu_-1") == ("skewgelu", -1.0, False) and parse_name("skewgelu_learn") == ("skewgelu", 0.0, True)
    assert parse_name("skewgelu_learn_0.5") == ("skewgelu", 0.5, True) and parse_name("gelu") == ("skewgelu", 0.0, False)
    # Gaussian averages against direct integration (Table 3 of the manuscript at q = 1)
    for a, (v_ref, g_ref) in {0.0: (0.42522, 0.45585), 1.0: (0.36000, 0.40311), -1.0: (0.50956, 0.55267)}.items():
        v, g = gauss_averages(a); assert abs(v - v_ref) < 2e-5 and abs(g - g_ref) < 2e-5, (a, v, g)
    # float32 forward/backward finite
    xf = torch.linspace(-30, 30, 1001, requires_grad=True)
    for name in ("skewgelu_1", "skewgelu_-1", "skewgelu_2", "skewgelu_learn"):
        act = make_activation(name); y = act(xf); g = torch.autograd.grad(y.sum(), xf)[0]
        assert torch.isfinite(y).all() and torch.isfinite(g).all()
    print("skewgelu.py self-check passed")


if __name__ == "__main__":
    _selfcheck()
