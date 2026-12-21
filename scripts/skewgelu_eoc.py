"""skewgelu_eoc.py -- the edge of chaos of SkewGELU_alpha on the (sigma_w, sigma_b) plane (Section 4.3, Figure 4)

  With weights N(0, sigma_w^2 / n) and biases N(0, sigma_b^2) the pre-activation variance obeys
  q_{l+1} = sigma_w^2 q_l v_alpha(q_l) + sigma_b^2 and the gain at a fixed point q* is chi(q*) = sigma_w^2 g_alpha(q*)
  (Theorem 8; v and g by Gauss-Hermite quadrature, skewgelu.gauss_averages). The edge of chaos is the set of
  (sigma_w, sigma_b) at which the variance map has a stable fixed point q* with chi(q*) = 1. Solving the two
  conditions for the two parameters gives the curve in closed parametric form, with q* as the parameter:

      sigma_w^2 = 1 / g_alpha(q*),        sigma_b^2 = q* (1 - v_alpha(q*) / g_alpha(q*)),

  valid where the fixed point is stable, i.e. where the slope of the variance map, sigma_w^2 (v + q v'), is below 1.
  The script tabulates the curve for several alpha, reports the landmarks quoted in the text and draws Figure 4.

  Outputs (default: ../results/tables/eoc_curves.csv, ../results/figures/fig4_eoc.png/.pdf)
  usage:  python skewgelu_eoc.py            (about one minute on a CPU; no data, no GPU)
"""
import os, sys, math
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skewgelu import gauss_averages

MINUS = "\u2212"
ALPHAS = [-2.0, -1.0, -0.5, 0.0, 1.0, 2.0]
QS = np.logspace(-4, 4, 1601)                      # fixed-point variances q*
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def curve(alpha):
    vg = np.array([gauss_averages(alpha, q) for q in QS]); v, g = vg[:, 0], vg[:, 1]
    dv = np.gradient(v, np.log(QS)) / QS                  # v'(q)
    sw2 = 1.0 / g; sb2 = QS * (1.0 - v / g); slope = sw2 * (v + QS * dv)
    stable = slope <= 1.0 + 1e-6
    return pd.DataFrame(dict(alpha=alpha, q_star=QS, v=v, g=g, sigma_w2=sw2, sigma_b2=sb2, slope=slope, stable=stable))


def landmarks(df):
    a = df.alpha.iloc[0]; st = df[df.stable]; un = df[~df.stable]
    fp0 = (0.5 - math.atan(a) / math.pi) ** 2
    out = dict(alpha=a, sigma_w2_at_q0=1.0 / fp0, sigma_w2_at_q1=float(np.interp(1.0, df.q_star, df.sigma_w2)),
               sigma_b2_at_q1=float(np.interp(1.0, df.q_star, df.sigma_b2)), max_sigma_b2=float(df.sigma_b2.max()),
               q_at_max_sigma_b2=float(df.q_star[df.sigma_b2.idxmax()]), min_sigma_w2_stable=float(st.sigma_w2.min()))
    small = un[un.q_star < 100.0]                          # instability of the small-variance branch (if any)
    if len(small):
        j = df.index[df.q_star > small.q_star.max()][0]
        out.update(q_min_stable=float(df.q_star[j]), sigma_b2_at_q_min=float(df.sigma_b2[j]), sigma_w2_at_q_min=float(df.sigma_w2[j]))
    else:
        out.update(q_min_stable=0.0, sigma_b2_at_q_min=0.0, sigma_w2_at_q_min=1.0 / fp0)
    return out


def plot(curves, outdir):
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 600, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    GREY = "#777777"; cols = {-2.0: "#1D9E75", -1.0: "#2E7D32", -0.5: "#7CB342", 0.0: "#534AB7", 1.0: "#BA7517", 2.0: "#C0392B"}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for a in [-1.0, -0.5, 0.0, 1.0]:
        df = curves[a]; q_turn = df.q_star[df.sigma_b2.idxmax()]          # the branch beyond the turning point returns to the ReLU point
        st = df[df.stable & (df.q_star <= q_turn)]; un = df[~df.stable & (df.q_star < 100)]
        lab = r"$\alpha$ = " + ("%g" % a).replace("-", MINUS) + (" (GELU)" if a == 0 else "")
        ax[0].plot(st.sigma_b2, st.sigma_w2, color=cols[a], lw=1.1, label=lab)
        if len(un): ax[0].plot(un.sigma_b2, un.sigma_w2, color=cols[a], lw=0.8, ls=":")
        q1 = df.iloc[(df.q_star - 1.0).abs().idxmin()]
        ax[0].plot([q1.sigma_b2], [q1.sigma_w2], marker="o", ms=3.2, color=cols[a], mfc="white", mew=1.0)
        ax[1].plot(st.sigma_b2, st.q_star, color=cols[a], lw=1.1, label=lab)
    ax[0].axhline(2.0, color=GREY, lw=0.5, ls="--"); ax[0].text(1.3e-3, 2.012, "ReLU value 2", fontsize=6.5, color=GREY)
    ax[0].set_xscale("log"); ax[0].set_xlim(1e-3, 30); ax[0].set_ylim(1.70, 2.55)
    ax[0].set_xlabel(r"bias variance $\sigma_b^2$"); ax[0].set_ylabel(r"$\sigma_w^2$ on the edge of chaos")
    ax[0].set_title("(a) edge of chaos (circles: $q^*$ = 1)", fontsize=9); ax[0].legend(fontsize=6.5, frameon=False, loc="upper right")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlim(1e-3, 30); ax[1].set_ylim(1e-2, 1e3)
    ax[1].set_xlabel(r"bias variance $\sigma_b^2$"); ax[1].set_ylabel(r"fixed-point variance $q^*$")
    ax[1].set_title("(b) $q^*$ along the stable branch", fontsize=9); ax[1].legend(fontsize=6.5, frameon=False, loc="upper left")
    for a_ in ax: a_.tick_params(labelsize=7.5)
    fig.tight_layout(w_pad=1.2)
    for ext in ("png", "pdf"): fig.savefig(os.path.join(outdir, "fig4_eoc." + ext), bbox_inches="tight")
    plt.close(fig)


def main():
    tab = os.path.join(ROOT, "tables"); figs = os.path.join(ROOT, "figures")
    os.makedirs(tab, exist_ok=True); os.makedirs(figs, exist_ok=True)
    curves = {a: curve(a) for a in ALPHAS}
    pd.concat(curves.values(), ignore_index=True).to_csv(os.path.join(tab, "eoc_curves.csv"), index=False)
    lm = pd.DataFrame([landmarks(curves[a]) for a in ALPHAS]); lm.to_csv(os.path.join(tab, "eoc_landmarks.csv"), index=False)
    pd.set_option("display.width", 200); print(lm.round(4).to_string(index=False))
    plot(curves, figs); print("wrote", os.path.join(figs, "fig4_eoc.png"))


if __name__ == "__main__":
    main()
