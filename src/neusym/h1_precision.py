# H1 precision by design: SD of the slope-ratio bivariate-probit lambda^2 across simulated data sets, for the
# H1 design (168 problems, 2-4 prefixes each, K = 6) against doubling K or doubling the problems (batch 2).
# Reports the approximate 95% width (3.92 SD) and the share of runs whose estimate minus 1.96 SD clears 0.5.
# K is fixed into the compiled likelihood at first use, so each design runs in its own process.
#   python src/neusym/h1_precision.py --design 0|1|2 --out results/neusym/gc/h1_precision_<d>.json
import argparse, json, os, sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import biprobit as BP  # noqa: E402

DESIGNS = {"current (168 problems, K 6)": (168, 6), "K 12": (168, 12), "336 problems (batch 2)": (336, 6)}


def draw(rng, mm, K, lam, gap=0.6, b=0.9, slope_sd=0.2):
    n = len(mm)
    aM = stats.norm.ppf(rng.uniform(0.15, 0.85, n)) * np.sqrt(1 + b ** 2)
    aP = aM + gap
    sM, sP = b * np.exp(rng.normal(0, slope_sd, n)), b * np.exp(rng.normal(0, slope_sd, n))
    g = np.repeat(np.arange(n), mm)
    z = rng.standard_normal(len(g))
    zP = lam * z + np.sqrt(1 - lam ** 2) * rng.standard_normal(len(g))
    yM = rng.binomial(K, stats.norm.cdf(aM[g] + sM[g] * z)).astype(float)
    yP = rng.binomial(K, stats.norm.cdf(aP[g] + sP[g] * zP)).astype(float)
    return g, yM, yP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--design", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = []
    for name, (n, K) in [list(DESIGNS.items())[a.design]]:
        mm = np.random.default_rng(0).choice([2, 3, 4, 4, 4], n)
        BP.K = K
        for lam in (0.75, 0.85):
            rng = np.random.default_rng(1)
            est = np.array([BP.fit(*draw(rng, mm, K, lam), ratio_slope=True)["lambda2"] for _ in range(a.reps)])
            sd = float(est.std())
            row = {"design": name, "problems": n, "prefixes": int(mm.sum()), "K": K, "truth": lam ** 2,
                   "mean": round(float(est.mean()), 4), "sd": round(sd, 4), "width95": round(3.92 * sd, 3),
                   "share_reads_shared": round(float(np.mean(est - 1.96 * sd > 0.5)), 3)}
            res.append(row)
            print(json.dumps(row), flush=True)
    json.dump({"reps": a.reps, "cases": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
