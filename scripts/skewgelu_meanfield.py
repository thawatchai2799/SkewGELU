"""
skewgelu_meanfield.py -- Section 5.1: mean-field predictions (Theorem 7) against random deep networks

  Fully connected networks of width n (default 2000) and depth L (default 50), weights N(0, sigma_w^2 / n),
  biases N(0, sigma_b^2), input of variance 1. For every alpha and every sigma_w on a grid we measure, layer by
  layer, (i) the pre-activation variance q_l, (ii) the gain of a random perturbation pushed through the
  linearised layer, ||delta h_{l+1}||^2 / ||delta h_l||^2, (iii) the mean activation; and compare (ii) with the
  prediction sigma_w^2 g_alpha(q_l) of Theorem 7, where g_alpha(q) = E[f'(sqrt(q) z)^2] is computed by
  Gauss-Hermite quadrature from the closed forms (skewgelu.gauss_averages), and (i) with the variance map
  q_{l+1} = sigma_w^2 q_l v_alpha(q_l) + sigma_b^2.

  Outputs in --outdir (default ./results_meanfield):
      meanfield_layers.csv    alpha, sigma_w, draw, layer, q_meas, q_pred, gain_meas, gain_pred, act_mean
      meanfield_summary.csv   per (alpha, sigma_w): layer-1 gain measured / predicted, mean activation, and the
                              sigma_w at which the measured layer-1 gain crosses 1
      fig4_meanfield.png/.pdf
  usage:  python skewgelu_meanfield.py            (a few minutes on a GPU, ~30 min on CPU with --width 500)
"""
import argparse, os, sys, math, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skewgelu import make_activation, gauss_averages


def run(alpha, sigma_w, sigma_b, n, L, draws, device, gen):
    act = make_activation("gelu" if alpha == 0 else "skewgelu_%g" % alpha).to(device)
    rows = []
    for d in range(draws):
        h = torch.randn(n, device=device, generator=gen)                      # q_0 = 1
        delta = torch.randn(n, device=device, generator=gen); delta = delta / delta.norm()
        q_pred = 1.0
        for l in range(1, L + 1):
            q_meas = (h * h).mean().item()
            hh = h.detach().requires_grad_(True)
            a = act(hh)
            fprime = torch.autograd.grad(a.sum(), hh)[0]
            W = torch.randn(n, n, device=device, generator=gen) * (sigma_w / math.sqrt(n))
            b = torch.randn(n, device=device, generator=gen) * sigma_b
            h_next = W @ a.detach() + b
            delta_next = W @ (fprime * delta)
            gain_meas = (delta_next.norm() ** 2 / delta.norm() ** 2).item()
            v, g = gauss_averages(alpha, q_meas)
            rows.append(dict(alpha=alpha, sigma_w=sigma_w, draw=d, layer=l, q_meas=q_meas, q_pred=q_pred,
                             gain_meas=gain_meas, gain_pred=sigma_w ** 2 * g, act_mean=a.mean().item(),
                             act_mean_pred=q_meas / math.sqrt(2 * math.pi * (1 + q_meas))))
            q_pred = sigma_w ** 2 * q_pred * gauss_averages(alpha, q_pred)[0] + sigma_b ** 2 if q_pred < 1e6 else q_pred
            h, delta = h_next, delta_next / delta_next.norm()
            if q_meas > 1e8:
                break
    return rows


MINUS = "\u2212"   # typographic minus sign in the figure labels (the source stays ASCII)


def plot_figure(summ, df, alphas, outdir):
    """Figure 4 of the manuscript from the summary and per-layer tables (also used by --replot)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 600, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    cols = {-2: "#1D9E75", -1: "#2E7D32", 0: "#534AB7", 1: "#BA7517", 2: "#C0392B"}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for alpha in alphas:
        s = summ[summ.alpha == alpha].sort_values("sigma_w"); c = cols.get(int(alpha), "k")
        ax[0].plot(s.sigma_w ** 2, s.gain_pred, color=c, lw=1.0)
        ax[0].errorbar(s.sigma_w ** 2, s.gain_meas, yerr=s.gain_meas_sd, color=c, ls="none", marker="o", ms=2.5, capsize=1.5,
                       label=r"$\alpha$ = %s" % ("%g" % alpha).replace("-", MINUS))
        d = df[(df.alpha == alpha) & (df.layer <= 10)]
        ax[1].scatter(d.gain_pred, d.gain_meas, s=2, color=c, alpha=0.4)
    ax[0].axhline(1, color="#777777", lw=0.5, ls=":"); ax[0].set_xlabel(r"$\sigma_w^2$"); ax[0].set_ylabel("per-layer gain at q = 1")
    ax[0].set_title("(a) layer-1 gain: lines predicted, points measured", fontsize=9); ax[0].legend(fontsize=6.5, frameon=False)
    lim = [0, max(2.0, float(df[df.layer <= 10].gain_pred.max()))]; ax[1].plot(lim, lim, color="#777777", lw=0.6)
    ax[1].set_xlabel(r"predicted gain $\sigma_w^2\, g_\alpha(q_l)$"); ax[1].set_ylabel("measured gain")
    ax[1].set_title("(b) layers 1\u201310, all " + r"$\sigma_w$", fontsize=9)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(outdir, "fig4_meanfield.png"), bbox_inches="tight"); fig.savefig(os.path.join(outdir, "fig4_meanfield.pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", nargs="+", type=float, default=[-2, -1, 0, 1, 2])
    ap.add_argument("--sigma-w", nargs=3, type=float, default=[0.5, 3.0, 40], metavar=("MIN", "MAX", "N"))
    ap.add_argument("--sigma-b", type=float, default=0.1)
    ap.add_argument("--width", type=int, default=2000)
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="./results_meanfield")
    ap.add_argument("--replot", action="store_true", help="redraw Figure 4 from the saved CSV files in --outdir, no GPU needed")
    args = ap.parse_args()
    if args.replot:
        summ = pd.read_csv(os.path.join(args.outdir, "meanfield_summary.csv")); df = pd.read_csv(os.path.join(args.outdir, "meanfield_layers.csv"))
        plot_figure(summ, df, sorted(summ.alpha.unique()), args.outdir); print("redrew Figure 4 in", args.outdir); return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)
    gen = torch.Generator(device=device); gen.manual_seed(args.seed)
    sws = np.linspace(args.sigma_w[0], args.sigma_w[1], int(args.sigma_w[2]))
    print("device = %s | width %d depth %d draws %d | alphas %s | %d values of sigma_w" % (device, args.width, args.depth, args.draws, args.alphas, len(sws)), flush=True)
    rows, t0 = [], time.time()
    for alpha in args.alphas:
        for sw in sws:
            rows += run(alpha, float(sw), args.sigma_b, args.width, args.depth, args.draws, device, gen)
        print("  alpha = %g done (%.0f s)" % (alpha, time.time() - t0), flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(args.outdir, "meanfield_layers.csv"), index=False)
    # summary at layer 1 (q = 1 exactly in expectation) and over the first 10 layers
    l1 = df[df.layer == 1].groupby(["alpha", "sigma_w"]).agg(gain_meas=("gain_meas", "mean"), gain_meas_sd=("gain_meas", "std"),
                                                             gain_pred=("gain_pred", "mean"), act_mean=("act_mean", "mean"),
                                                             act_mean_pred=("act_mean_pred", "mean")).reset_index()
    l10 = df[df.layer <= 10].groupby(["alpha", "sigma_w"]).apply(lambda g: pd.Series(dict(rel_err_10=np.mean(np.abs(g.gain_meas / g.gain_pred - 1))))).reset_index()
    summ = l1.merge(l10, on=["alpha", "sigma_w"])
    summ.to_csv(os.path.join(args.outdir, "meanfield_summary.csv"), index=False)
    print("\nlayer-1 gain (q = 1): measured vs predicted, and sigma_w^2 at which the measured gain crosses 1")
    out = []
    for alpha in args.alphas:
        s = summ[summ.alpha == alpha].sort_values("sigma_w")
        cross = np.interp(1.0, s.gain_meas.values, s.sigma_w.values) ** 2
        g1 = gauss_averages(alpha, 1.0)[1]
        print("  alpha = %5.2f : max |meas/pred - 1| over sigma_w = %.3f ; crossing sigma_w^2 = %.3f (predicted 1/g = %.3f) ; mean activation at q=1: %.4f (pred %.4f)"
              % (alpha, np.max(np.abs(s.gain_meas / s.gain_pred - 1)), cross, 1 / g1, s.act_mean.mean(), s.act_mean_pred.mean()))
        out.append(dict(alpha=alpha, crossing_sigma_w2_measured=cross, predicted_1_over_g=1 / g1, max_rel_err_layer1=np.max(np.abs(s.gain_meas / s.gain_pred - 1)),
                        mean_rel_err_10layers=s.rel_err_10.mean(), act_mean=s.act_mean.mean()))
    pd.DataFrame(out).to_csv(os.path.join(args.outdir, "meanfield_crossings.csv"), index=False)
    plot_figure(summ, df, args.alphas, args.outdir)
    print("\nwrote", args.outdir)


if __name__ == "__main__":
    main()
