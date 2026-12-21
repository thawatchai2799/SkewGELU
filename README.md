# SkewGELU: the skew-normal GELU

SkewGELU is GELU with the standard normal gate replaced by the CDF of the Azzalini skew-normal
law with shape `alpha`:

```
SkewGELU_alpha(x) = x * F_alpha(x),   F_alpha(x) = Phi(x) - 2 T(x, alpha)      (Owen's T function)
alpha = 0   : GELU
alpha = +1  : gate Phi(x)^2            (CDF of the maximum of two independent standard normals)
alpha = -1  : gate 2 Phi(x) - Phi(x)^2 (CDF of the minimum)
```

By Owen's identity the skewed unit is GELU plus an odd function, `-2 x T(x, alpha)`, whereas every
unit built from a symmetric gate (GELU, Swish, LapLU, pSigLU) has the odd part `x/2` exactly.
This repository contains the code, the raw per-seed results and the statistics script of the
accompanying manuscript on SkewGELU.

## The activation

```python
import torch, torch.nn as nn

def Phi(x):
    return 0.5 * (1.0 + torch.erf(x / 2 ** 0.5))

class SkewGELU1(nn.Module):          # alpha = +1
    def forward(self, x):
        return x * Phi(x) ** 2

class SkewGELUm1(nn.Module):         # alpha = -1
    def forward(self, x):
        p = Phi(x)
        return x * p * (2.0 - p)
```

`scripts/skewgelu.py` is the reference implementation used by every experiment: exact closed forms at
alpha = 0, +1, -1, a 24-point Gauss-Legendre quadrature of Owen's T for any other alpha
(differentiable in x and in alpha), a learnable alpha per layer, the per-layer statistics recorder
of Section 5.2, and the Gaussian averages `gauss_averages(alpha, q)` of Theorem 7.

Activation names accepted by every script: `gelu`, `relu`, `skewgelu_<alpha>` (e.g. `skewgelu_1`,
`skewgelu_-1`, `skewgelu_0.5`), `skewgelu_learn` (learnable alpha initialised at 0), `skewgelu_learn_<alpha0>`.

## Repository layout

```
scripts/
  skewgelu.py               the activation, name parsing, learnable alpha, statistics (python skewgelu.py runs a self-check)
  verify_skewgelu.py        numerical / symbolic check of every formula and constant of the manuscript
  skewgelu_meanfield.py     Section 5.1: random deep networks against the mean-field predictions (Theorem 8)
  skewgelu_depth.py         Section 5.3: depth sweep, mismatched versus balanced initialisation
  skewgelu_cnn.py           Sections 5.2 and 5.4: compact CNN on CIFAR-100 with per-layer statistics and paired tests
  skewgelu_cnn_plain.py     Section 5.5: the compact CNN without BatchNorm, trained from the predicted weight scale
  run_all.py                the main programme in one resumable command
  run_extra.py              the additional runs (Gaussian-input depth check, seeds 5-9 and alpha = -1/2 of the
                            depth sweep, plain CNN) in one resumable command with progress and ETA
  stats_skewgelu.py         tables and figures of Section 5 from results/
  make_figures.py           the data-free figures of the manuscript (Figures 1-3)
figures/                 Figures 1-3 (PNG 600 dpi and PDF)
results/                 raw per-seed results of every run of the paper (results_cnn, results_depth,
                         results_depth_gauss, results_cnn_plain, results_meanfield), the tables and
                         figures of Section 5 (tables/, figures/), stats_skewgelu_output.txt and the run logs
requirements.txt
```

## Requirements

Python 3.9 or newer, PyTorch with CUDA and torchvision (install these first from
https://pytorch.org/get-started/locally/ for your CUDA version, e.g.
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`),
then numpy, pandas, scipy, sympy, matplotlib: `pip install -r requirements.txt`.

## Reproducing the experiments

```
cd scripts
python skewgelu.py                   # self-check (seconds)
python run_all.py --smoke         # 3-minute CPU check of every stage with fake data
python run_all.py                 # the main programme (about 16 GPU-hours, see below)
python run_extra.py               # the additional runs (about 10 GPU-hours)
python stats_skewgelu.py             # tables and figures from ../results
python skewgelu_meanfield.py --replot --outdir ../results/results_meanfield   # redraw Figure 4 from the saved CSVs
```

`run_all.py` runs, in order, `verify` (a minute), `meanfield` (minutes on a GPU), `depth` (a few
hours: 3 activations x 4 depths x 3 initialisations x 5 seeds) and `cnn` (about 10-15 hours:
4 activations x 10 seeds x 50 epochs on one RTX 4050 Laptop GPU). `run_extra.py` adds, in order,
the depth sweep at initialisation with Gaussian inputs (5 seeds), seeds 5-9 of the depth sweep and
the member alpha = -1/2 (10 seeds), and the plain CNN of Section 5.5 (5 configurations x 5 seeds x
30 epochs). Every stage is resumable
(re-running the same command skips finished runs and continues an interrupted run from its last
epoch); stages can be skipped (`--skip cnn`) or given extra arguments (`--cnn-args "--seeds 5"`).

## Related work

LapLU: IEEE Access 14 (2026) 177054-177069, doi:10.1109/ACCESS.2026.3750622.
pSigLU: Symmetry 18 (2026) 2078, doi:10.3390/sym18122078.
SkewGELU: this repository; the manuscript reference will be added on publication.
