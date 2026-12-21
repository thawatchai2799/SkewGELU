"""
run_extra.py -- the additional experiments of the revision, in one resumable command with an overall progress bar

  Stages, in order (each resumable; finished runs are never repeated):
      1. gauss      skewgelu_depth.py with Gaussian N(0, 1) inputs, initialisation ratios only (no training):
                    separates the failure of the single-variance prediction for alpha = +1 (data) from the theory  (~10-15 min)
      2. depth10    skewgelu_depth.py, seeds 5-9 for the three units of Table 5, and alpha = -1/2 with 10 seeds   (~3-4 h)
      3. cnnplain   skewgelu_cnn_plain.py, the compact CNN without BatchNorm from the predicted weight scale       (~7-9 h)
  Results go to ../results/results_depth_gauss/, ../results/results_depth/ (appended) and ../results/results_cnn_plain/.
  The overall line printed after every finished run gives the percentage of the whole programme and the
  estimated date and time of completion.

  usage:  python run_extra.py                    python run_extra.py --smoke     (CPU check with fake data, ~3 min)
          python run_extra.py --only cnnplain    python run_extra.py --skip gauss
"""
import argparse, os, sys, subprocess, time, json, re
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["gauss", "depth10", "cnnplain"]
EST_SEC = {"gauss": 3.0, "depth10": 45.0, "cnnplain": 1100.0}   # prior per-run estimates, replaced by measurements as runs finish
ORIGINAL_DEPTH_RUNS = 180   # runs already in results_depth/checkpoint.jsonl from the original sweep (5 seeds x 4 depths x 3 units x 3 scales)
DONE_RE = re.compile(r"\] DONE ")
DUR_RE = re.compile(r"\((?:(\d+)h )?(?:(\d+)m )?(\d+)s\)")   # "(37s)", "(18m 5s)", "(1h 2m 3s)" as printed by the stage scripts


def parse_secs(line):
    m = DUR_RE.findall(line)
    if not m: return None
    h, mi, se = m[-1]
    return int(h or 0) * 3600 + int(mi or 0) * 60 + int(se)


def count_ckpt(path):
    if not os.path.exists(path): return 0
    n = 0
    for line in open(path):
        try: json.loads(line); n += 1
        except json.JSONDecodeError: pass
    return n


def fmt(sec):
    sec = int(round(sec)); h = sec // 3600; m = (sec % 3600) // 60
    return ("%dh %02dm" % (h, m)) if h else ("%dm" % m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=[], choices=STAGES)
    ap.add_argument("--only", nargs="*", default=None, choices=STAGES)
    ap.add_argument("--results-root", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--data-root", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cnn-seeds", type=int, default=5)
    ap.add_argument("--cnn-epochs", type=int, default=30)
    args = ap.parse_args()
    root = os.path.abspath(args.results_root)
    if args.smoke: root = os.path.join(root, "smoke_extra")
    os.makedirs(root, exist_ok=True); log_path = os.path.join(root, "run_extra_log.txt"); py = sys.executable
    stages = [s for s in (args.only or STAGES) if s not in args.skip]
    D = os.path.join(HERE, "skewgelu_depth.py"); P = os.path.join(HERE, "skewgelu_cnn_plain.py")
    py = [py, "-u"]   # unbuffered child output, so that every line reaches the screen and the log at once
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    acts3 = ["skewgelu_-1", "gelu", "skewgelu_1"]; inits3 = ["balanced", "gelu", "own"]
    if args.smoke:
        depths = ["3", "6"]; common = ["--width", "64", "--fake-data", "256"]
        plan = {
            "gauss":    [(py + [D, "--outdir", os.path.join(root, "results_depth_gauss"), "--depths"] + depths + ["--epochs", "0", "--seeds", "2", "--activations"] + acts3 + ["--inits"] + inits3 + common, 2 * 2 * 3 * 3)],
            "depth10":  [(py + [D, "--outdir", os.path.join(root, "results_depth"), "--depths"] + depths + ["--epochs", "1", "--seeds", "1", "--seed-start", "5", "--activations"] + acts3 + ["--inits"] + inits3 + common, 1 * 2 * 3 * 3),
                         (py + [D, "--outdir", os.path.join(root, "results_depth"), "--depths"] + depths + ["--epochs", "1", "--seeds", "2", "--activations", "skewgelu_-0.5", "--inits"] + inits3 + common, 2 * 2 * 1 * 3)],
            "cnnplain": [(py + [P, "--outdir", os.path.join(root, "results_cnn_plain"), "--epochs", "1", "--seeds", "1", "--fake-data", "256"], 5)],
        }
    else:
        dr = ["--data-root", args.data_root]
        plan = {
            "gauss":    [(py + [D, "--outdir", os.path.join(root, "results_depth_gauss"), "--epochs", "0", "--seeds", "5", "--activations"] + acts3 + ["--inits"] + inits3 + ["--fake-data", "2048"], 5 * 4 * 3 * 3)],
            "depth10":  [(py + [D, "--outdir", os.path.join(root, "results_depth"), "--seeds", "5", "--seed-start", "5", "--activations"] + acts3 + ["--inits"] + inits3 + dr, 5 * 4 * 3 * 3),
                         (py + [D, "--outdir", os.path.join(root, "results_depth"), "--seeds", "10", "--activations", "skewgelu_-0.5", "--inits"] + inits3 + dr, 10 * 4 * 1 * 3)],
            "cnnplain": [(py + [P, "--outdir", os.path.join(root, "results_cnn_plain"), "--seeds", str(args.cnn_seeds), "--epochs", str(args.cnn_epochs)] + dr, args.cnn_seeds * 5)],
        }
    # overall bookkeeping: runs per stage, runs already done (from the checkpoints), measured durations
    todo = {st: sum(n for _, n in plan[st]) for st in stages}
    ckpt_of = {"gauss": os.path.join(root, "results_depth_gauss", "checkpoint.jsonl"),
               "depth10": os.path.join(root, "results_depth", "checkpoint.jsonl"),
               "cnnplain": os.path.join(root, "results_cnn_plain", "checkpoint.jsonl")}
    def already(st):   # runs of this stage that an earlier invocation finished (the original 5-seed sweep shares results_depth)
        pre = count_ckpt(ckpt_of[st]) - (ORIGINAL_DEPTH_RUNS if (st == "depth10" and not args.smoke) else 0)
        return max(0, min(pre, todo[st]))
    finished = {st: already(st) for st in stages}; measured = {st: [] for st in stages}
    def overall():
        total = sum(todo.values()); done_all = 0; left = 0.0
        for st in stages:
            d = min(finished[st], todo[st]); done_all += d
            per = (sum(measured[st]) / len(measured[st])) if measured[st] else EST_SEC[st]
            left += max(todo[st] - d, 0) * per
        pct = 100.0 * done_all / max(total, 1); now = datetime.now()
        return "OVERALL %5.1f%% of all %d runs done | time left ~%s | est. finish %s" % (pct, total, fmt(left), (now + timedelta(seconds=left)).strftime("%a %Y-%m-%d %H:%M"))
    print("run_extra.py started %s | stages: %s | results in %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), " ".join(stages), root))
    print(overall())
    t_all = time.time()
    for st in stages:
        # runs of this stage that an earlier invocation already finished count as done
        finished[st] = already(st)
        for cmd, n_runs in plan[st]:
            print("\n" + "=" * 78 + "\n[%s] stage %s: %s\n" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), st, " ".join(cmd)) + "=" * 78)
            with open(log_path, "a", encoding="utf-8") as log:
                log.write("\n# %s\n# %s\n" % (datetime.now().isoformat(), " ".join(cmd)))
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8", errors="replace", env=env)
                for line in p.stdout:
                    sys.stdout.write(line); sys.stdout.flush(); log.write(line)
                    if DONE_RE.search(line):
                        finished[st] += 1
                        sec = parse_secs(line)
                        if sec is not None: measured[st].append(sec)
                        msg = "    " + overall() + "\n"; sys.stdout.write(msg); sys.stdout.flush(); log.write(msg)
                p.wait()
            if p.returncode != 0:
                print("\nstage %s failed with exit code %d -- fix the problem and re-run run_extra.py (finished runs are kept)" % (st, p.returncode)); sys.exit(p.returncode)
    print("\nrun_extra.py finished in %.1f h at %s." % ((time.time() - t_all) / 3600.0, datetime.now().strftime("%Y-%m-%d %H:%M")))
    print("Next: zip the results folder (results_depth_gauss, results_depth, results_cnn_plain, run_extra_log.txt) and send it.")


if __name__ == "__main__":
    main()
