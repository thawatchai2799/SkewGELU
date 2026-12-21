"""
skewgelu_cnn_plain.py -- the compact CNN WITHOUT BatchNorm, trained from the weight scale that Theorem 8 predicts

  Question answered: does the gradient-preserving scale sigma_w^2 = 1/g_alpha(1) of the theory matter in a real
  (convolutional) network once normalisation layers are removed?  The architecture is the six-convolution CNN of
  skewgelu_cnn.py with every BatchNorm removed; weights of every convolution and linear layer are N(0, sigma_w^2 / fan_in),
  biases 0; SGD with momentum 0.9, cosine schedule, batch 128 (the optimiser of the depth sweep, so that the
  initial scale is not undone by a per-parameter adaptive step).  For each activation the scale is either
      own   : 1/g_alpha(1), the gradient-preserving scale of that activation (Table 3 of the manuscript), or
      gelu  : 1/g_0(1) = 2.19, GELU's scale applied to the skewed unit (what a practitioner does by default), or
      a number.
  Recorded per run: the squared gradient-norm ratio between the first convolution and the last hidden layer at
  initialisation (one batch), test accuracy per epoch, final and best accuracy.  Resumable (checkpoint.jsonl).

  usage:  python skewgelu_cnn_plain.py --outdir ../results/results_cnn_plain
          python skewgelu_cnn_plain.py --epochs 1 --seeds 1 --fake-data 256 --outdir smoke
"""
import argparse, os, sys, time, json, csv, math, functools
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

print = functools.partial(print, flush=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skewgelu import make_activation, gauss_averages, parse_name
import skewgelu_cnn as C


class PlainCNN(nn.Module):
    """skewgelu_cnn.SmallCNN with every BatchNorm removed and an explicit weight scale."""
    def __init__(self, act_name, sigma_w2, n_classes=100):
        super().__init__()
        def act():
            return make_activation(act_name)
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), act(),
            nn.Conv2d(32, 32, 3, padding=1), act(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), act(),
            nn.Conv2d(64, 64, 3, padding=1), act(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), act(),
            nn.Conv2d(128, 128, 3, padding=1), act(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, 256), act(), nn.Dropout(0.3), nn.Linear(256, n_classes))
        out = self.classifier[4]
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                fan_in = m.weight[0].numel()
                s2 = 1.0 if m is out else sigma_w2          # output layer at 1/fan_in, as in skewgelu_depth.py
                nn.init.normal_(m.weight, 0.0, math.sqrt(s2 / fan_in)); nn.init.zeros_(m.bias)
        self.first_conv = self.features[0]; self.last_hidden = self.classifier[1]

    def forward(self, x, keep=False):
        if not keep:
            return self.classifier(self.features(x))
        # keep the first and the last hidden pre-activations for the gradient-norm ratio
        h1 = self.first_conv(x); h1.retain_grad(); self.pre_first = h1
        x = h1
        for m in list(self.features)[1:]:
            x = m(x)
        x = self.classifier[0](x)
        hL = self.last_hidden(x); hL.retain_grad(); self.pre_last = hL
        x = hL
        for m in list(self.classifier)[2:]:
            x = m(x)
        return x


def grad_norm_ratio(model, x, y, device):
    model.zero_grad(set_to_none=True)
    out = model(x.to(device), keep=True)
    nn.functional.cross_entropy(out, y.to(device)).backward()
    g1 = model.pre_first.grad.norm().item(); gL = model.pre_last.grad.norm().item()
    model.zero_grad(set_to_none=True); model.pre_first = model.pre_last = None
    return (g1 / max(gL, 1e-300)) ** 2


def train_one(act_name, sigma_w2, seed, epochs, lr, device, data_root, dataset="cifar100"):
    C.set_seed(seed)
    train_loader, test_loader, n_classes = C.get_loaders(dataset, data_root=data_root)
    model = PlainCNN(act_name, sigma_w2, n_classes=n_classes).to(device)
    model.eval()                       # no dropout noise in the initialisation measurement
    xb, yb = next(iter(train_loader)); ratio0 = grad_norm_ratio(model, xb, yb, device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(); history = []; best = 0.0
    for ep in range(epochs):
        model.train(); loss_sum = nb = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = crit(model(x), y)
            if not torch.isfinite(loss):
                break
            loss.backward(); opt.step(); loss_sum += loss.item(); nb += 1
        sched.step()
        acc = C.evaluate(model, test_loader, device); best = max(best, acc)
        history.append(dict(epoch=ep, train_loss=round(loss_sum / max(nb, 1), 5), test_acc=round(acc, 5)))
        if (ep + 1) % 10 == 0 and ep + 1 < epochs:
            print("      [%s] %s sigma_w^2=%.2f seed%d epoch %d/%d  test_acc %.4f" % (datetime.now().strftime("%H:%M:%S"), act_name, sigma_w2, seed, ep + 1, epochs, acc))
    return dict(grad_ratio_init=ratio0, final_acc=history[-1]["test_acc"] if history else float("nan"), best_acc=best, history=history)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["gelu:gelu", "skewgelu_-1:own", "skewgelu_-1:gelu", "skewgelu_1:own", "skewgelu_1:gelu"],
                    help="activation:init pairs; init = own | gelu | <number>")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--outdir", default="./results_cnn_plain")
    ap.add_argument("--fake-data", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    C.FAKE_DATA = args.fake_data or None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True); ckpt = os.path.join(args.outdir, "checkpoint.jsonl")
    if args.fresh and os.path.exists(ckpt):
        os.remove(ckpt)
    print("device = %s | outdir = %s | started %s" % (device, args.outdir, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    g_cache = {}
    def g1(alpha):
        if alpha not in g_cache: g_cache[alpha] = gauss_averages(alpha, 1.0)[1]
        return g_cache[alpha]
    def scale(act, init):
        alpha = parse_name(act)[1]
        if init == "own": return 1.0 / g1(alpha)
        if init == "gelu": return 1.0 / g1(0.0)
        return float(init)
    cfgs = [tuple(c.split(":")) for c in args.configs]
    for a, i in cfgs: make_activation(a); scale(a, i)
    jobs = [(s, a, i) for s in range(args.seed_start, args.seed_start + args.seeds) for (a, i) in cfgs]
    done, rows = {}, []
    if os.path.exists(ckpt):
        for line in open(ckpt):
            try: r = json.loads(line)
            except json.JSONDecodeError: continue
            done[(r["seed"], r["activation"], r["init"])] = r; rows.append(r)
    total = len(jobs); completed = sum(1 for j in jobs if j in done)
    print("%d runs (%d done); configs: %s" % (total, completed, " ".join("%s:%s(%.2f)" % (a, i, scale(a, i)) for a, i in cfgs)))
    durations = [r["seconds"] for r in rows]
    with open(ckpt, "a") as ck:
        for (s, a, i) in jobs:
            if (s, a, i) in done: continue
            t0 = time.time(); sw2 = scale(a, i)
            r = train_one(a, sw2, s, args.epochs, args.lr, device, args.data_root)
            rec = dict(seed=s, activation=a, init=i, sigma_w2=sw2, grad_ratio_init=r["grad_ratio_init"], final_acc=r["final_acc"],
                       best_acc=r["best_acc"], seconds=round(time.time() - t0, 1), history=r["history"])
            ck.write(json.dumps(rec) + "\n"); ck.flush(); rows.append(rec); done[(s, a, i)] = rec; completed += 1; durations.append(rec["seconds"])
            now = datetime.now(); left = (total - completed) * sum(durations) / len(durations)
            print("[%s] DONE %s init=%s (sigma_w^2=%.2f) seed%d: final=%.4f best=%.4f grad-ratio init %.3g (%s)" % (now.strftime("%Y-%m-%d %H:%M:%S"), a, i, sw2, s, r["final_acc"], r["best_acc"], r["grad_ratio_init"], C._fmt_hms(rec["seconds"])))
            print("    progress : %d/%d runs (%.1f%%)   time left: ~%s (est. finish %s)" % (completed, total, 100.0 * completed / total, C._fmt_hms(left), (now + timedelta(seconds=left)).strftime("%a %Y-%m-%d %H:%M")))
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "history"} for r in rows])
    df.to_csv(os.path.join(args.outdir, "raw_results.csv"), index=False)
    with open(os.path.join(args.outdir, "history_long.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["seed", "activation", "init", "epoch", "train_loss", "test_acc"])
        for r in rows:
            for h in r["history"]: w.writerow([r["seed"], r["activation"], r["init"], h["epoch"], h["train_loss"], h["test_acc"]])
    summ = df.groupby(["activation", "init"]).agg(n=("seed", "count"), sigma_w2=("sigma_w2", "first"), acc_mean=("final_acc", "mean"), acc_std=("final_acc", "std"),
                                                   grad_ratio_med=("grad_ratio_init", "median")).reset_index()
    summ.to_csv(os.path.join(args.outdir, "summary.csv"), index=False)
    print("\n" + summ.to_string(index=False))
    print("\nAll done at %s. Results in: %s/" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), args.outdir))


if __name__ == "__main__":
    main()
