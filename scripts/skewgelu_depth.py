"""
skewgelu_depth.py -- Section 5.3: depth sweep with the predicted (gradient-preserving) initialisation

  Plain fully connected networks (no normalisation, no skip connections) of width W (default 500) and depth
  L in {20, 50, 100, 200} on CIFAR-10 with flattened, standardised inputs; weights N(0, sigma_w^2 / fan_in),
  biases 0; SGD with momentum 0.9, learning rate 1e-2, batch 128, a few epochs. For each alpha and depth the
  weight scale is either "balanced" -- the sigma_w^2 at which the mean-field prediction (variance map of
  Theorem 8 iterated over the L layers, times the gains) gives a squared-gradient-norm ratio of exactly 1 between
  the first and the last layer -- or "gelu", the balanced scale of GELU applied to the skewed unit (the mismatch a
  practitioner makes by keeping GELU's initialisation). Note that the single-layer scale 1/g_alpha(1) of Table 3
  does not balance a deep network, because the pre-activation variance drifts with depth; "--inits own" tests it.
  Recorded per run: the ratio of the squared gradient norms with respect to the first and the last hidden
  pre-activation at initialisation (one batch), its mean-field prediction (product over layers of
  sigma_w^2 g_alpha(q_l), with q_l from the variance map), train loss and test accuracy per epoch.

  Outputs in --outdir (default ./results_depth): checkpoint.jsonl, raw_results.csv, history_long.csv, summary.csv
  usage:  python skewgelu_depth.py                       (72 runs; a few hours on a laptop GPU)
          python skewgelu_depth.py --epochs 0            (initialisation ratios only, no training; minutes)
          python skewgelu_depth.py --depths 3 5 --epochs 1 --seeds 1 --fake-data 512 --outdir smoke
"""
import argparse, os, sys, time, json, csv, functools, math
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

print = functools.partial(print, flush=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skewgelu import make_activation, gauss_averages, parse_name, learnable_alphas

FAKE_DATA = None


def get_data(data_root):
    if FAKE_DATA:
        g = torch.Generator().manual_seed(0)
        x = torch.randn(FAKE_DATA, 3072, generator=g); y = torch.randint(0, 10, (FAKE_DATA,), generator=g)
        return (x, y), (x, y)
    import torchvision
    tr = torchvision.datasets.CIFAR10(data_root, train=True, download=True)
    te = torchvision.datasets.CIFAR10(data_root, train=False, download=True)
    xtr = torch.tensor(tr.data, dtype=torch.float32).reshape(len(tr), -1) / 255.0
    xte = torch.tensor(te.data, dtype=torch.float32).reshape(len(te), -1) / 255.0
    mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True) + 1e-6
    return (((xtr - mu) / sd), torch.tensor(tr.targets)), (((xte - mu) / sd), torch.tensor(te.targets))


class DeepMLP(nn.Module):
    def __init__(self, act_name, depth, width, sigma_w2, in_dim=3072, n_classes=10):
        super().__init__()
        dims = [in_dim] + [width] * depth
        self.linears = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(depth)])
        self.acts = nn.ModuleList([make_activation(act_name) for _ in range(depth)])
        self.out = nn.Linear(width, n_classes)
        for lin in self.linears:
            nn.init.normal_(lin.weight, 0.0, math.sqrt(sigma_w2 / lin.in_features)); nn.init.zeros_(lin.bias)
        nn.init.normal_(self.out.weight, 0.0, math.sqrt(1.0 / width)); nn.init.zeros_(self.out.bias)

    def forward(self, x, keep=False):
        self.pre = []
        for lin, act in zip(self.linears, self.acts):
            x = lin(x)
            if keep:
                x.retain_grad(); self.pre.append(x)
            x = act(x)
        return self.out(x)


def grad_norm_ratio(model, x, y, device):
    """||dL/dh_1||^2 / ||dL/dh_L||^2 (squared norms) for the first and last hidden pre-activations, one batch, at initialisation."""
    model.zero_grad(set_to_none=True)
    out = model(x.to(device), keep=True)
    nn.functional.cross_entropy(out, y.to(device)).backward()
    g1 = model.pre[0].grad.norm().item(); gL = model.pre[-1].grad.norm().item()
    model.zero_grad(set_to_none=True); model.pre = []
    return (g1 / max(gL, 1e-300)) ** 2


def train_one(act_name, depth, width, sigma_w2, seed, epochs, lr, device, data, batch=128):
    torch.manual_seed(seed); np.random.seed(seed)
    (xtr, ytr), (xte, yte) = data
    model = DeepMLP(act_name, depth, width, sigma_w2).to(device)
    ratio0 = grad_norm_ratio(model, xtr[:batch], ytr[:batch], device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    hist = []
    n = len(xtr)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n); loss_sum = nb = 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, yb = xtr[idx].to(device), ytr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(xb), yb)
            if not torch.isfinite(loss):
                break
            loss.backward(); opt.step(); loss_sum += loss.item(); nb += 1
        model.eval(); correct = 0
        with torch.no_grad():
            for i in range(0, len(xte), 1000):
                correct += (model(xte[i:i + 1000].to(device)).argmax(1).cpu() == yte[i:i + 1000]).sum().item()
        acc = correct / len(xte)
        hist.append(dict(epoch=ep, train_loss=(loss_sum / nb) if nb else float("nan"), test_acc=acc))
    if not hist:                                   # --epochs 0: initialisation statistics only
        hist = [dict(epoch=-1, train_loss=float("nan"), test_acc=float("nan"))]
    return dict(grad_ratio_init=ratio0, final_acc=hist[-1]["test_acc"], best_acc=max(h["test_acc"] for h in hist), history=hist,
                alphas_final=learnable_alphas(model))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activations", nargs="+", default=["skewgelu_-1", "gelu", "skewgelu_1"])
    ap.add_argument("--depths", nargs="+", type=int, default=[20, 50, 100, 200])
    ap.add_argument("--inits", nargs="+", default=["balanced", "gelu"], help="balanced: the depth-aware scale of the theory for this alpha; gelu: GELU's balanced scale; own: 1/g_alpha(1); or a number")
    ap.add_argument("--width", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--outdir", default="./results_depth")
    ap.add_argument("--fake-data", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    global FAKE_DATA; FAKE_DATA = args.fake_data or None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)
    ckpt = os.path.join(args.outdir, "checkpoint.jsonl")
    if args.fresh and os.path.exists(ckpt):
        os.remove(ckpt)
    print("device = %s | outdir = %s | started %s" % (device, args.outdir, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    data = get_data(args.data_root)
    g_cache = {}
    def g1(alpha):
        if alpha not in g_cache: g_cache[alpha] = gauss_averages(alpha, 1.0)[1]
        return g_cache[alpha]
    def predicted_ratio(alpha, sw2, L):
        """||dL/dh_1||^2 / ||dL/dh_L||^2 predicted by iterating the variance map q_{l+1} = sw2 q_l v(q_l) from q_1 = sw2
        (standardised inputs) and multiplying the per-layer gains sw2 g(q_l), l = 1..L-1."""
        q, logprod = sw2, 0.0
        for l in range(1, L):
            v, g = gauss_averages(alpha, q)
            logprod += math.log(sw2 * g); q = sw2 * q * v
            if q > 1e12: break
        return math.exp(logprod)
    bal_cache = {}
    def balanced(alpha, L):
        """sigma_w^2 at which the predicted gradient-norm ratio over L layers equals 1 (bisection in log sigma_w^2)."""
        key = (alpha, L)
        if key not in bal_cache:
            lo, hi = math.log(0.3), math.log(10.0)
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if predicted_ratio(alpha, math.exp(mid), L) > 1.0: hi = mid
                else: lo = mid
            bal_cache[key] = math.exp(0.5 * (lo + hi))
        return bal_cache[key]
    def scale(act, init, L):
        alpha = parse_name(act)[1]
        if init == "own": return 1.0 / g1(alpha)                 # gradient-preserving at q = 1 (Table 3)
        if init == "balanced": return balanced(alpha, L)         # predicted ratio over the whole depth equal to 1
        if init == "gelu": return balanced(0.0, L)               # GELU's balanced scale applied to every activation
        return float(init)
    jobs = [(s, L, a, i) for s in range(args.seed_start, args.seed_start + args.seeds) for L in args.depths for a in args.activations for i in args.inits]
    done, rows = {}, []
    if os.path.exists(ckpt):
        for line in open(ckpt):
            try: r = json.loads(line)
            except json.JSONDecodeError: continue
            done[(r["seed"], r["depth"], r["activation"], r["init"])] = r; rows.append(r)
    total = len(jobs); completed = sum(1 for j in jobs if j in done)
    print("%d runs (%d done)" % (total, completed))
    durations = [r["seconds"] for r in rows]
    with open(ckpt, "a") as ck:
        for (s, L, a, i) in jobs:
            if (s, L, a, i) in done: continue
            t0 = time.time(); sw2 = scale(a, i, L)
            r = train_one(a, L, args.width, sw2, s, args.epochs, args.lr, device, data)
            alpha = parse_name(a)[1]
            rec = dict(seed=s, depth=L, activation=a, init=i, sigma_w2=sw2, grad_ratio_init=r["grad_ratio_init"],
                       grad_ratio_pred=predicted_ratio(alpha, sw2, L), final_acc=r["final_acc"], best_acc=r["best_acc"],
                       seconds=round(time.time() - t0, 1), history=r["history"], alphas_final=r["alphas_final"])
            ck.write(json.dumps(rec) + "\n"); ck.flush(); rows.append(rec); done[(s, L, a, i)] = rec; completed += 1; durations.append(rec["seconds"])
            now = datetime.now(); left = (total - completed) * sum(durations) / len(durations)
            print("[%s] DONE L=%d %s init=%s (sigma_w^2=%.3f) seed%d: acc=%.4f grad-ratio init %.3g (pred %.3g) (%ds)  %d/%d, left ~%dm (est. %s)"
                  % (now.strftime("%H:%M:%S"), L, a, i, sw2, s, r["final_acc"], r["grad_ratio_init"], rec["grad_ratio_pred"], rec["seconds"],
                     completed, total, left / 60, (now + timedelta(seconds=left)).strftime("%a %H:%M")))
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("history", "alphas_final")} for r in rows])
    df.to_csv(os.path.join(args.outdir, "raw_results.csv"), index=False)
    with open(os.path.join(args.outdir, "history_long.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["seed", "depth", "activation", "init", "epoch", "train_loss", "test_acc"])
        for r in rows:
            for h in r["history"]: w.writerow([r["seed"], r["depth"], r["activation"], r["init"], h["epoch"], h["train_loss"], h["test_acc"]])
    summ = df.groupby(["depth", "activation", "init"]).agg(n=("seed", "count"), acc_mean=("final_acc", "mean"), acc_std=("final_acc", "std"),
                                                            grad_ratio_med=("grad_ratio_init", "median"), grad_ratio_pred=("grad_ratio_pred", "first")).reset_index()
    summ.to_csv(os.path.join(args.outdir, "summary.csv"), index=False)
    print("\n" + summ.to_string(index=False))


if __name__ == "__main__":
    main()
