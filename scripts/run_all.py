"""
run_all.py -- the whole SkewGELU experimental programme in one resumable command

  Stages, in order:
      1. verify_skewgelu.py      check of every formula and constant of the manuscript            (a minute)
      2. skewgelu_meanfield.py   Section 5.1, random deep networks against Theorem 8              (minutes on a GPU)
      3. skewgelu_depth.py       Section 5.3, depth sweep with the mismatched / balanced scales   (hours)
      4. skewgelu_cnn.py         Sections 5.2 and 5.4, compact CNN on CIFAR-100, 10 seeds        (about 10-15 h)
  Every stage is resumable; re-running the command skips finished runs. Results go to ../results/results_<stage>/.
  usage:  python run_all.py                         python run_all.py --smoke     (3-minute CPU check with fake data)
          python run_all.py --skip cnn              python run_all.py --cnn-args "--seeds 5"
"""
import argparse, os, sys, subprocess, shlex, time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["verify", "meanfield", "depth", "cnn"]
SCRIPT = {"verify": "verify_skewgelu.py", "meanfield": "skewgelu_meanfield.py", "depth": "skewgelu_depth.py", "cnn": "skewgelu_cnn.py"}
OUTDIR = {"meanfield": "results_meanfield", "depth": "results_depth", "cnn": "results_cnn"}


def run(cmd, log_path):
    print("\n" + "=" * 78 + "\n[%s] %s\n" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), " ".join(cmd)) + "=" * 78, flush=True)
    with open(log_path, "a") as log:
        log.write("\n# %s\n# %s\n" % (datetime.now().isoformat(), " ".join(cmd)))
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line); sys.stdout.flush(); log.write(line)
        p.wait()
    if p.returncode != 0:
        print("\nstage failed with exit code %d -- fix the problem and re-run run_all.py (finished runs are kept)" % p.returncode); sys.exit(p.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=[], choices=STAGES)
    ap.add_argument("--only", nargs="*", default=None, choices=STAGES)
    ap.add_argument("--results-root", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--data-root", default=os.path.join(HERE, "..", "data"))
    for st in STAGES:
        ap.add_argument("--%s-args" % st, default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    root = os.path.abspath(args.results_root)
    if args.smoke: root = os.path.join(root, "smoke")
    os.makedirs(root, exist_ok=True); log_path = os.path.join(root, "run_all_log.txt"); py = sys.executable
    stages = [s for s in (args.only or STAGES) if s not in args.skip]
    print("run_all.py started %s | stages: %s | results in %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), " ".join(stages), root))
    S = {}
    if args.smoke:
        S["meanfield"] = ["--width", "300", "--depth", "8", "--draws", "3", "--sigma-w", "1", "2", "4", "--alphas", "-1", "0", "1"]
        S["depth"] = ["--depths", "3", "6", "--epochs", "1", "--seeds", "1", "--width", "64", "--fake-data", "256"]
        S["cnn"] = ["--preset", "quick", "--epochs", "1", "--seeds", "1", "--fake-data", "256"]
    else:
        S["depth"] = ["--data-root", args.data_root, "--inits", "balanced", "gelu", "own", "--seeds", "5"]; S["cnn"] = ["--data-root", args.data_root]
    t0 = time.time()
    for st in stages:
        cmd = [py, os.path.join(HERE, SCRIPT[st])]
        if st in OUTDIR: cmd += ["--outdir", os.path.join(root, OUTDIR[st])]
        cmd += S.get(st, []) + shlex.split(getattr(args, "%s_args" % st))
        run(cmd, log_path)
    print("\nrun_all.py finished in %.1f h. Next: python stats_skewgelu.py %s" % ((time.time() - t0) / 3600.0, root))


if __name__ == "__main__":
    main()
