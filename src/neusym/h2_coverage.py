# coverage of H2's problem-cluster percentile interval for delta_M - delta_P and of the phi-gap interval
# (red-team item 12, Amendment 6), at the calibrated design (310 sites, 2 per problem, K = 12, peer baseline from G-T)
#   python src/neusym/h2_coverage.py --reps 100 --boot 200 --out results/neusym/gc/h2_coverage.json
import argparse, json, os, sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harm as H  # noqa: E402
import h2_power as HP  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mu_P, s = HP.calibrate(HP.GT)
    rng = np.random.default_rng(23)
    res = {"K": a.K, "reps": a.reps, "boot": a.boot, "cases": []}
    for dmu, gap in ((0.0, 0.0), (0.0, 0.2), (0.5, 0.0), (0.5, 0.2)):
        cov, covf, fp, n_bad = [], [], [], []
        for r in range(a.reps):
            d = H.simulate(rng, 310, 2, a.K, {"M": mu_P + dmu, "P": mu_P}, {"M": 0.6 + gap, "P": 0.6}, {"M": s, "P": s})
            c = H.contrast(d, a.K, B=a.boot, seed=r)
            # true plain-loss gap for this design, by Monte Carlo over the site distribution
            u = rng.normal(0, s, 200000)
            tf = lambda mu, dl: 1 - stats.norm.cdf(mu + u - dl).mean() / stats.norm.cdf(mu + u).mean()
            phi_true = tf(mu_P + dmu, 0.6 + gap) - tf(mu_P, 0.6)
            cov.append(c["gap_ci"][0] <= gap <= c["gap_ci"][1])
            covf.append(c["phi_gap_ci"][0] <= phi_true <= c["phi_gap_ci"][1])
            fp.append(c["gap_ci"][0] > 0 if gap == 0 else c["gap_ci"][1] < 0)
            n_bad.append(c["boot_fits_failed_or_at_bound"])
        row = {"mu_M_minus_mu_P": dmu, "gap": gap, "coverage_delta_gap": float(np.mean(cov)),
               "coverage_phi_gap": float(np.mean(covf)), "wrong_direction_or_false_positive": float(np.mean(fp)),
               "mc_se_coverage": float(np.sqrt(0.95 * 0.05 / a.reps)), "boot_fits_flagged": float(np.mean(n_bad))}
        res["cases"].append(row)
        print(json.dumps(row), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
