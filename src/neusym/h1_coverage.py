# coverage of H1's confirmatory interval (red-team item 11, Amendment 6): the slope-ratio bivariate probit with the
# problem-cluster bootstrap exactly as h1.boot runs it, on data simulated as in h1_precision (168 problems, 2-4
# prefixes, slope sd 0.2). Reports, per truth, coverage of the percentile and bias-corrected intervals and the share
# of runs read "predominantly shared" (lower bound > 0.5). Shard with --seed; merge the JSONs.
#   python src/neusym/h1_coverage.py --lam2 0.5 --K 12 --reps 20 --boot 300 --seed 0 --out cov_0.json
import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import biprobit as BP  # noqa: E402
import h1 as H1  # noqa: E402
import h1_precision as HP  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam2", type=float, required=True)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    BP.K = H1.K = a.K
    mm = np.random.default_rng(0).choice([2, 3, 4, 4, 4], 168)
    rng = np.random.default_rng(1000 + a.seed)
    rows = []
    for r in range(a.reps):
        g, yM, yP = HP.draw(rng, mm, a.K, np.sqrt(a.lam2))
        YM = np.stack([(np.arange(a.K) < y).astype(float) for y in yM])
        YP = np.stack([(np.arange(a.K) < y).astype(float) for y in yP])
        o = H1.boot(g, YM, YP, None, a.boot, seed=a.seed * 1000 + r, log=open(os.devnull, "w"))["peer"]
        rows.append({"est": o["lambda2"], "ci": o["lambda2_ci"], "ci_bc": o["lambda2_ci_bc"]})
    cov = lambda k: float(np.mean([x[k][0] <= a.lam2 <= x[k][1] for x in rows]))
    shared = lambda k: float(np.mean([x[k][0] > 0.5 for x in rows]))
    res = {"lam2": a.lam2, "K": a.K, "reps": a.reps, "boot": a.boot, "seed": a.seed,
           "coverage": cov("ci"), "coverage_bc": cov("ci_bc"), "reads_shared": shared("ci"),
           "reads_shared_bc": shared("ci_bc"), "mean_est": float(np.mean([x["est"] for x in rows])), "rows": rows}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))


if __name__ == "__main__":
    main()
