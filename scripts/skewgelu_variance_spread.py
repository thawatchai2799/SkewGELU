"""skewgelu_variance_spread.py -- per-sample variance spread in deep plain networks (Section 5.3, Figure 6)

  The single-variance mean-field theory follows one pre-activation variance q_l through the network. At finite width
  the variance differs from sample to sample, and Section 5.3 attributes the departures of the measured gradient
  ratio from the prediction (SkewGELU_1 at GELU's scale on CIFAR-10; SkewGELU_1 at its single-layer scale 2.48 at
  L = 200) to the spread of these per-sample variances, amplified layer by layer where the variance map is unstable.
  This script measures that spread directly, at initialisation, in the networks of the depth sweep (width 500,
  L = 200, weights N(0, sigma_w^2 / fan_in), biases 0): for one batch of 128 CIFAR-10 images (flattened,
  standardised per pixel) and for 128 Gaussian inputs of unit variance, it records at every layer the per-sample
  variance of the pre-activations, and, for every sample, the squared norm of the gradient of its own loss with
  respect to the first hidden pre-activation. Everything is computed in double precision.

  Outputs in --outdir (default ../results/results_variance_spread):
      spread_by_layer.csv     unit, sigma_w2, input, seed, layer, mean/std/min/max of the per-sample variance
      per_sample_last.csv     unit, sigma_w2, input, seed, sample, variance at layers 1, 100, L and grad norm at layer 1
      fig6_variance_spread.png/.pdf
  usage:  python skewgelu_variance_spread.py --data-root ./data        (a few minutes on a CPU)
          python skewgelu_variance_spread.py --fake-data 128 --seeds 1   (smoke test without CIFAR-10)
"""
import argparse, os, sys, math, functools
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

print = functools.partial(print, flush=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skewgelu_depth as SD
from skewgelu_depth import DeepMLP

MINUS = "\u2212"
CONFIGS = [("skewgelu_1", 2.48, "SkewGELU$_1$, scale 2.48"), ("gelu", 2.19, "GELU, scale 2.19"), ("skewgelu_-1", 1.81, "SkewGELU$_{" + MINUS + "1}$, scale 1.81")]


def per_sample_stats(model, x, y, device, grad=True):
    """per-sample pre-activation variance at every layer, and (optionally) per-sample squared gradient norm at layer 1."""
    model.eval(); x = x.double().to(device); y = y.to(device)
    out = model(x, keep=True)                                   # keep=True retains the pre-activations (needs grad mode)
    var = torch.stack([h.detach().var(dim=1, unbiased=False) for h in model.pre], dim=1).cpu().numpy()   # (batch, L)
    model.zero_grad(set_to_none=True); model.pre = []
    g1 = np.full(len(x), np.nan)
    if grad:
        for i in range(len(x)):
            model.zero_grad(set_to_none=True)
            out = model(x[i:i + 1], keep=True)
            nn.functional.cross_entropy(out, y[i:i + 1]).backward()
            g1[i] = model.pre[0].grad.norm().item() ** 2
    model.zero_grad(set_to_none=True); model.pre = []
    return var, g1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=200); ap.add_argument("--width", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--data-root", default="./data"); ap.add_argument("--fake-data", type=int, default=0)
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "results_variance_spread"))
    ap.add_argument("--replot", action="store_true", help="redraw the figure from the CSV files in --outdir without running")
    args = ap.parse_args(); os.makedirs(args.outdir, exist_ok=True)
    if args.replot:
        plot(pd.read_csv(os.path.join(args.outdir, "spread_by_layer.csv")), pd.read_csv(os.path.join(args.outdir, "per_sample_last.csv")), args); return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    SD.FAKE_DATA = args.fake_data
    (xtr, ytr), _ = SD.get_data(args.data_root)
    xb, yb = xtr[:args.batch], ytr[:args.batch]
    gen = torch.Generator().manual_seed(123)
    xg = torch.randn(args.batch, xb.shape[1], generator=gen); yg = torch.randint(0, 10, (args.batch,), generator=gen)
    rows, per = [], []
    for act, sw2, _ in CONFIGS:
        for seed in range(args.seeds):
            torch.manual_seed(seed); np.random.seed(seed)
            model = DeepMLP(act, args.depth, args.width, sw2).double().to(device)   # double precision: variances span many decades at L = 200
            for inp, (x, y) in (("cifar10" if not args.fake_data else "fake", (xb, yb)), ("gaussian", (xg, yg))):
                var, g1 = per_sample_stats(model, x, y, device, grad=True)
                for l in range(args.depth):
                    v = var[:, l]
                    rows.append(dict(unit=act, sigma_w2=sw2, input=inp, seed=seed, layer=l + 1, mean=v.mean(), std=v.std(),
                                     rel_std=v.std() / max(v.mean(), 1e-300), min=v.min(), max=v.max(), median=np.median(v)))
                for i in range(len(x)):
                    per.append(dict(unit=act, sigma_w2=sw2, input=inp, seed=seed, sample=i, var_layer1=var[i, 0],
                                    var_layer100=var[i, min(99, args.depth - 1)], var_last=var[i, -1], grad2_layer1=g1[i]))
                print(f"{act:12s} {sw2:5.2f} {inp:8s} seed {seed}: rel. spread of the per-sample variance at layer 1 / {args.depth}: "
                      f"{rows[-args.depth]['rel_std']:.3f} / {rows[-1]['rel_std']:.3f}; max/min variance at layer {args.depth}: {rows[-1]['max'] / max(rows[-1]['min'], 1e-300):.3g}")
    df = pd.DataFrame(rows); dp = pd.DataFrame(per)
    df.to_csv(os.path.join(args.outdir, "spread_by_layer.csv"), index=False); dp.to_csv(os.path.join(args.outdir, "per_sample_last.csv"), index=False)
    plot(df, dp, args)


def plot(df, dp, args):
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 600, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    GREY = "#777777"; cols = {"skewgelu_-1": "#2E7D32", "gelu": "#534AB7", "skewgelu_1": "#BA7517"}
    data_name = "fake" if args.fake_data else "cifar10"; data_label = "fake" if args.fake_data else "CIFAR-10"
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for act, sw2, lab in CONFIGS:
        for inp, ls in ((data_name, "-"), ("gaussian", "--")):
            d = df[(df.unit == act) & (df.input == inp)].groupby("layer").rel_std.median()
            ax[0].plot(d.index, d.values, color=cols[act], ls=ls, lw=1.0, label=lab if inp == data_name else None)
    ax[0].set_yscale("log"); ax[0].set_xlabel("layer"); ax[0].set_ylabel("std / mean of the per-sample variance", fontsize=7.5)
    ax[0].set_title("(a) spread with depth\n(solid: %s; dashed: Gaussian inputs)" % data_label, fontsize=7.5); ax[0].legend(fontsize=6, frameon=False)
    sel = dp[dp.unit == "skewgelu_1"]
    bins = np.linspace(-170, 30, 41)
    v = sel[sel.input == data_name].var_last.values; v = v[v > 0]
    ax[1].hist(np.log10(v), bins=bins, color="#BA7517", alpha=0.6, label=data_label)
    v = sel[sel.input == "gaussian"].var_last.values; v = v[v > 0]
    ax[1].hist(np.log10(v), bins=bins, histtype="step", color="black", lw=0.9, label="Gaussian inputs")
    ax[1].set_xlabel("log$_{10}$ per-sample variance, layer %d" % args.depth, fontsize=7.5); ax[1].set_ylabel("samples (%d seeds)" % args.seeds, fontsize=7.5)
    ax[1].set_title("(b) SkewGELU$_1$ at scale 2.48\n(variance at the last layer)", fontsize=7.5); ax[1].legend(fontsize=6, frameon=False, loc="upper center")
    # (c) the outcome of every sample is decided by its first-layer variance relative to the unstable fixed point q* of the map
    from skewgelu import gauss_averages
    from scipy.optimize import brentq
    for act, sw2, lab in CONFIGS[:2]:
        alpha = float(act.split("_")[1]) if act.startswith("skewgelu_") else 0.0
        qstar = brentq(lambda q: sw2 * gauss_averages(alpha, q)[0] - 1.0, 0.2, 50.0)
        for inp, mk, fc in ((data_name, "o", cols[act]), ("gaussian", "o", "none")):
            s_ = dp[(dp.unit == act) & (dp.input == inp)]
            ax[2].scatter(s_.var_layer1, s_.var_last.clip(lower=1e-170), s=5, marker=mk, facecolors=fc, edgecolors=cols[act], linewidths=0.4, alpha=0.6,
                          label=("%s, %s" % (lab.split(",")[0], data_label)) if inp == data_name else "same, Gaussian inputs")
        ax[2].axvline(qstar, color=cols[act], ls=":", lw=0.8)
    ax[2].set_yscale("log"); ax[2].set_ylim(1e-175, 1e25); ax[2].set_xlim(0, 8); ax[2].set_xticks([0, 2, 4, 6, 8])
    ax[2].set_xlabel("per-sample variance, layer 1", fontsize=7.5); ax[2].set_ylabel("per-sample variance, layer %d" % args.depth, fontsize=7.5)
    ax[2].set_title("(c) outcome against the first-layer variance\n(dotted: unstable fixed point q* of each scale)", fontsize=7.5)
    ax[2].legend(fontsize=5.5, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.42))
    for a_ in ax: a_.tick_params(labelsize=7)
    fig.tight_layout(w_pad=1.0)
    for ext in ("png", "pdf"): fig.savefig(os.path.join(args.outdir, "fig6_variance_spread." + ext), bbox_inches="tight")
    plt.close(fig); print("wrote", os.path.join(args.outdir, "fig6_variance_spread.png"))


if __name__ == "__main__":
    main()
