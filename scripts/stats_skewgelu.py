"""
stats_skewgelu.py -- tables and figures of the experimental section from the raw results

  usage:  python stats_skewgelu.py [results_root]      (default ../results, where run_all.py writes)
  reads   results_meanfield/ (Section 5.1), results_cnn/ (5.2, 5.4), results_depth/ (5.3),
          results_depth_gauss/ (5.3, Gaussian inputs, run_extra.py), results_cnn_plain/ (5.5, run_extra.py)
  writes  stats_skewgelu_output.txt, tables/table3_layer_stats.csv, table4_depth.csv, table4_depth_gauss.csv,
          table5_cnn.csv, table5_alpha_final.csv, table6_cnn_plain.csv, table6_cnn_plain_tests.csv,
          meanfield_crossings.csv (copied), figures/fig5_alpha_trajectory.png
  Paired t-tests against GELU matched by seed, Holm-Bonferroni within the table.
"""
import os, sys, shutil
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skewgelu import pretty_name

R = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
TAB, FIG = os.path.join(R, "tables"), os.path.join(R, "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
OUT = []


def say(s=""):
    print(s); OUT.append(s)


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(run, 1.0)
    return adj


def fmt_p(p):
    return "-" if (p is None or np.isnan(p)) else ("<0.001" if p < 0.001 else "%.3f" % p)


def load(sub, name):
    p = os.path.join(R, sub, name); return pd.read_csv(p) if os.path.exists(p) else None


def meanfield():
    df = load("results_meanfield", "meanfield_crossings.csv")
    if df is None:
        say("(Section 5.1: no results yet)"); return
    say("=" * 90); say("SECTION 5.1  mean-field predictions on random networks (layer-1 gain, q = 1)")
    for r in df.itertuples():
        say("  alpha = %5.2f : measured crossing sigma_w^2 = %.3f  predicted 1/g_alpha(1) = %.3f  max rel. err. (layer 1) %.3f  mean rel. err. (layers 1-10) %.3f  mean activation %.4f"
            % (r.alpha, r.crossing_sigma_w2_measured, r.predicted_1_over_g, r.max_rel_err_layer1, r.mean_rel_err_10layers, r.act_mean))
    shutil.copy(os.path.join(R, "results_meanfield", "meanfield_crossings.csv"), os.path.join(TAB, "meanfield_crossings.csv"))
    for f in ("fig4_meanfield.png", "fig4_meanfield.pdf"):
        p = os.path.join(R, "results_meanfield", f)
        if os.path.exists(p): shutil.copy(p, os.path.join(FIG, f))


def layer_stats():
    st = load("results_cnn", "activation_stats.csv")
    if st is None:
        say("(Section 5.2: no results yet)"); return
    say("=" * 90); say("TABLE 4  per-layer statistics on the trained compact CNN (mean over seeds): pre-activation mean / variance / skewness, mean activation, mean derivative")
    g = st.groupby(["dataset", "activation", "layer"]).agg(preact_mean=("preact_mean", "mean"), preact_var=("preact_var", "mean"), preact_skew=("preact_skew", "mean"),
                                                            act_mean=("act_mean", "mean"), act_mean_sd=("act_mean", "std"), deriv_mean=("deriv_mean", "mean"), n=("seed", "count")).reset_index()
    g["label"] = g.activation.map(pretty_name)
    g.to_csv(os.path.join(TAB, "table3_layer_stats.csv"), index=False)
    for ds in g.dataset.unique():
        say("  %s" % ds)
        for r in g[g.dataset == ds].itertuples():
            say("    %-28s layer %d  n=%2d  preact mean %+.3f var %.3f skew %+.3f   act mean %.4f (sd %.4f)   deriv mean %.4f"
                % (r.label, r.layer, r.n, r.preact_mean, r.preact_var, r.preact_skew, r.act_mean, r.act_mean_sd, r.deriv_mean))
        # Theorem 5 / 8 contrast: spread of act_mean and deriv_mean across activations, per layer
        piv_a = g[g.dataset == ds].pivot(index="layer", columns="activation", values="act_mean")
        piv_d = g[g.dataset == ds].pivot(index="layer", columns="activation", values="deriv_mean")
        say("    spread across activations, max over layers: mean activation %.4f ; mean derivative %.4f"
            % ((piv_a.max(axis=1) - piv_a.min(axis=1)).max(), (piv_d.max(axis=1) - piv_d.min(axis=1)).max()))


def depth():
    df = load("results_depth", "raw_results.csv")
    if df is None:
        say("(Section 5.3: no results yet)"); return
    say("=" * 90); say("TABLE 5  depth sweep: test accuracy (mean +/- sd) and squared-gradient-norm ratio first/last layer at initialisation (median measured, predicted)")
    df = df.copy(); df["trained"] = (df.final_acc > 0.15).astype(int)          # a seed counts as trained if above 15% (chance is 10%)
    t = df.groupby(["depth", "activation", "init"]).agg(n=("seed", "count"), sigma_w2=("sigma_w2", "first"), acc_mean=("final_acc", "mean"), acc_sd=("final_acc", "std"),
                                                         ratio_meas=("grad_ratio_init", "median"), ratio_pred=("grad_ratio_pred", "first"),
                                                         n_trained=("trained", "sum")).reset_index()
    t["label"] = t.activation.map(pretty_name); t.to_csv(os.path.join(TAB, "table4_depth.csv"), index=False)
    for r in t.itertuples():
        say("    L=%3d  %-24s init %-9s sigma_w^2 %.3f  n=%d  acc %.4f +/- %.4f  (trained %d/%d)   grad ratio measured %.3g  predicted %.3g"
            % (r.depth, r.label, r.init, r.sigma_w2, r.n, r.acc_mean, r.acc_sd, r.n_trained, r.n, r.ratio_meas, r.ratio_pred))
    dg = load("results_depth_gauss", "raw_results.csv")
    if dg is not None:
        say("=" * 90); say("TABLE 5b depth sweep with Gaussian inputs (no training): gradient-norm ratio at initialisation, median over seeds, next to the CIFAR-10 median and the prediction")
        g = dg.groupby(["depth", "activation", "init"]).agg(n=("seed", "count"), sigma_w2=("sigma_w2", "first"), ratio_gauss=("grad_ratio_init", "median"),
                                                            ratio_pred=("grad_ratio_pred", "first")).reset_index()
        g = g.merge(t[["depth", "activation", "init", "ratio_meas"]].rename(columns={"ratio_meas": "ratio_cifar"}), on=["depth", "activation", "init"], how="left")
        g["label"] = g.activation.map(pretty_name); g.to_csv(os.path.join(TAB, "table4_depth_gauss.csv"), index=False)
        for r in g.itertuples():
            say("    L=%3d  %-24s init %-9s sigma_w^2 %.3f  n=%d  ratio Gaussian inputs %.3g   CIFAR-10 %.3g   predicted %.3g"
                % (r.depth, r.label, r.init, r.sigma_w2, r.n, r.ratio_gauss, r.ratio_cifar if not np.isnan(r.ratio_cifar) else float("nan"), r.ratio_pred))


def cnn_plain():
    df = load("results_cnn_plain", "raw_results.csv")
    if df is None:
        say("(Section 5.5: no results yet)"); return
    say("=" * 90); say("TABLE 7  plain CNN (no normalisation) on CIFAR-100: the predicted weight scale 1/g_alpha(1) against GELU's scale; test accuracy and gradient-norm ratio at initialisation")
    df = df.copy(); df["cfg"] = df.activation + "/" + df.init
    t = df.groupby(["activation", "init"]).agg(n=("seed", "count"), sigma_w2=("sigma_w2", "first"), acc_mean=("final_acc", "mean"), acc_sd=("final_acc", "std"),
                                                 ratio_med=("grad_ratio_init", "median"), ratio_min=("grad_ratio_init", "min"), ratio_max=("grad_ratio_init", "max")).reset_index()
    t["label"] = t.activation.map(pretty_name); t.to_csv(os.path.join(TAB, "table6_cnn_plain.csv"), index=False)
    for r in t.itertuples():
        say("    %-24s init %-5s sigma_w^2 %.3f  n=%d  acc %.4f +/- %.4f   grad ratio median %.2f (range %.2f-%.2f)"
            % (r.label, r.init, r.sigma_w2, r.n, r.acc_mean, r.acc_sd, r.ratio_med, r.ratio_min, r.ratio_max))
    P = df.pivot_table(index="seed", columns="cfg", values="final_acc", aggfunc="first") * 100
    comps = [("skewgelu_-1/own", "skewgelu_-1/gelu", "SkewGELU_-1: predicted scale vs GELU's scale"),
             ("skewgelu_1/own", "skewgelu_1/gelu", "SkewGELU_1: predicted scale vs GELU's scale"),
             ("skewgelu_-1/own", "gelu/gelu", "SkewGELU_-1 at its predicted scale vs GELU"),
             ("skewgelu_1/own", "gelu/gelu", "SkewGELU_1 at its predicted scale vs GELU"),
             ("skewgelu_-1/gelu", "gelu/gelu", "SkewGELU_-1 at GELU's scale vs GELU"),
             ("skewgelu_1/gelu", "gelu/gelu", "SkewGELU_1 at GELU's scale vs GELU")]
    rows = []
    for a, b, lab in comps:
        if a not in P or b not in P:
            continue
        d = (P[a] - P[b]).dropna(); n = len(d)
        if n < 2:
            continue
        tt = stats.ttest_rel(P.loc[d.index, a], P.loc[d.index, b]); hw = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
        rows.append(dict(comparison=lab, a=a, b=b, n=n, delta_pp=d.mean(), ci_low=d.mean() - hw, ci_high=d.mean() + hw, p=tt.pvalue))
    if rows:
        c = pd.DataFrame(rows); c["p_holm"] = holm(c.p); c["sig"] = np.where(c.p_holm < 0.05, "*", "")
        c.to_csv(os.path.join(TAB, "table6_cnn_plain_tests.csv"), index=False)
        say("  paired t-tests by seed, Holm over the %d comparisons:" % len(c))
        for r in c.itertuples():
            say("    %-48s delta %+.2f pp  95%% CI [%+.2f, %+.2f]  p %s  Holm %s %s" % (r.comparison, r.delta_pp, r.ci_low, r.ci_high, fmt_p(r.p), fmt_p(r.p_holm), r.sig))


def cnn():
    df = load("results_cnn", "raw_results.csv")
    if df is None:
        say("(Section 5.4: no results yet)"); return
    say("=" * 90); say("TABLE 6  compact CNN: test accuracy (%), paired t-test against GELU matched by seed, Holm within the table")
    rows = []
    for ds in df.dataset.unique():
        d = df[df.dataset == ds]; P = d.pivot(index="seed", columns="activation", values="final_acc") * 100
        for act in P.columns:
            v = P[act].dropna()
            if act != "gelu" and "gelu" in P:
                pair = P[[act, "gelu"]].dropna(); p = stats.ttest_rel(pair[act], pair["gelu"]).pvalue if len(pair) > 1 else np.nan
                diff = pair[act] - pair["gelu"]; delta = diff.mean(); n = len(pair)
                half = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan   # 95% CI of the paired difference
                ci_lo, ci_hi = delta - half, delta + half
            else:
                p, delta, n, ci_lo, ci_hi = np.nan, 0.0, len(v), np.nan, np.nan
            rows.append(dict(dataset=ds, activation=act, label=pretty_name(act), n=len(v), mean=v.mean(), sd=v.std(ddof=1), delta_vs_gelu=delta, ci95_lo=ci_lo, ci95_hi=ci_hi, n_paired=n, p=p))
    t = pd.DataFrame(rows); m = t.p.notna(); t.loc[m, "p_holm"] = holm(t.loc[m, "p"]); t["sig"] = np.where(m & (t.p_holm < 0.05), "*", "")
    t.to_csv(os.path.join(TAB, "table5_cnn.csv"), index=False)
    for r in t.itertuples():
        ci = "95%% CI [%+.2f, %+.2f]" % (r.ci95_lo, r.ci95_hi) if not np.isnan(r.ci95_lo) else "95% CI -"
        say("    %-10s %-30s n=%2d  %6.2f +/- %4.2f  delta %+5.2f pp  %-22s p %-7s Holm %-7s %s" % (r.dataset, r.label, r.n, r.mean, r.sd, r.delta_vs_gelu, ci, fmt_p(r.p), fmt_p(r.p_holm), r.sig))
    ah = load("results_cnn", "alpha_history.csv")
    if ah is not None and len(ah):
        last = ah[ah.epoch == ah.epoch.max()]
        med = last.groupby(["dataset", "layer"])["alpha"].median().unstack("layer")
        med.to_csv(os.path.join(TAB, "table5_alpha_final.csv"))
        say("  learnable alpha, final value per layer (median over seeds):"); say("    " + med.round(3).to_string().replace("\n", "\n    "))
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 600, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
        for ds in ah.dataset.unique():
            d = ah[ah.dataset == ds]; tr = d.groupby(["layer", "epoch"])["alpha"].median().unstack("layer")
            fig, ax = plt.subplots(figsize=(4.4, 2.5))
            palette = ["#1f3b73", "#2a7f62", "#7b4ea3", "#b5651d", "#00707a", "#5c5c5c", "#a01c1c"]
            for i, layer in enumerate(tr.columns):
                ax.plot(tr.index + 1, tr[layer], color=palette[i % len(palette)], lw=1.6 if i == len(tr.columns) - 1 else 1.0, label="layer %d" % layer)
            ax.axhline(0, color="#777777", lw=0.5, ls=":"); ax.set_xlabel("epoch"); ax.set_ylabel(r"$\alpha$ (median over seeds)"); ax.set_title("learnable skewness, %s" % ("CIFAR-100" if ds == "cifar100" else ds), fontsize=9)
            ax.legend(fontsize=6, frameon=False, ncol=1, loc="center left", bbox_to_anchor=(1.02, 0.5)); fig.tight_layout()   # legend outside the axes so that no curve crosses it
            fig.savefig(os.path.join(FIG, "fig5_alpha_trajectory_%s.png" % ds), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig5_alpha_trajectory_%s.pdf" % ds), bbox_inches="tight"); plt.close(fig)
            say("  figure written: figures/fig5_alpha_trajectory_%s.png" % ds)


def main():
    say("stats_skewgelu.py  results root: %s" % R)
    meanfield(); layer_stats(); depth(); cnn(); cnn_plain()
    with open(os.path.join(R, "stats_skewgelu_output.txt"), "w") as f:
        f.write("\n".join(OUT) + "\n")
    print("\nreport written to %s" % os.path.join(R, "stats_skewgelu_output.txt"))


if __name__ == "__main__":
    main()
