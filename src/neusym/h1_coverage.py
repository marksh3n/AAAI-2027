# coverage of H1's confirmatory interval (red-team item 11, Amendment 6): the slope-ratio bivariate probit with the
# problem-cluster bootstrap exactly as h1.boot runs it, on data simulated as in h1_precision (168 problems, 2-4
# prefixes, slope sd 0.2). Reports, per truth, coverage of the percentile and bias-corrected intervals and the share
# of runs read "predominantly shared" (lower bound > 0.5) with its MC SE. On Modal: scripts/h1cov_modal.py.
#   python src/neusym/h1_coverage.py --lam2 0.5,0.72 --reps 100 --boot 200 --out results/neusym/gc/h1_coverage.json
import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import biprobit as BP  # noqa: E402
import h1 as H1  # noqa: E402
import h1_precision as HP  # noqa: E402


def one(job):
    # one simulated data set: (lam2, K, boot, seed, r) -> its estimate and intervals
    lam2, K, boot, seed, r = job
    BP.K = H1.K = K
    mm = np.random.default_rng(0).choice([2, 3, 4, 4, 4], 168)
    g, yM, yP = HP.draw(np.random.default_rng([seed, r]), mm, K, np.sqrt(lam2))
    YM = np.stack([(np.arange(K) < y).astype(float) for y in yM])
    YP = np.stack([(np.arange(K) < y).astype(float) for y in yP])
    o = H1.boot(g, YM, YP, None, boot, seed=seed * 1000 + r, log=open(os.devnull, "w"))
    return {"lam2": lam2, "r": r, "est": o["peer"]["lambda2"], "ci": o["peer"]["lambda2_ci"],
            "ci_bc": o["peer"]["lambda2_ci_bc"], "fits_failed": o["boot_fits_failed"]}


def summarize(rows):
    out = []
    for lam2 in sorted({x["lam2"] for x in rows}):
        x = [y for y in rows if y["lam2"] == lam2]
        n = len(x)
        rate = lambda f: float(np.mean([f(y) for y in x]))
        sh, shb = rate(lambda y: y["ci"][0] > 0.5), rate(lambda y: y["ci_bc"][0] > 0.5)
        out.append({"lam2": lam2, "reps": n, "coverage": rate(lambda y: y["ci"][0] <= lam2 <= y["ci"][1]),
                    "coverage_bc": rate(lambda y: y["ci_bc"][0] <= lam2 <= y["ci_bc"][1]),
                    "reads_shared": sh, "reads_shared_mc_se": float(np.sqrt(max(sh, 0.05) * (1 - max(sh, 0.05)) / n)),
                    "reads_shared_bc": shb, "mean_est": rate(lambda y: y["est"]),
                    "fits_failed": int(sum(y["fits_failed"] or 0 for y in x))})
    return out


def jobs(lam2s, reps, K, boot, seed):
    return [(l, K, boot, seed, r) for l in lam2s for r in range(reps)]


def main(argv=None, mapper=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam2", default="0.5,0.72")
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    js = jobs([float(x) for x in a.lam2.split(",")], a.reps, a.K, a.boot, a.seed)
    if mapper is None and a.workers > 1:
        from multiprocessing import get_context
        mapper = lambda j: get_context("spawn").Pool(a.workers).imap_unordered(one, j)
    rows = list((mapper or (lambda j: map(one, j)))(js))
    res = {"K": a.K, "boot": a.boot, "seed": a.seed, "summary": summarize(rows), "rows": rows}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
