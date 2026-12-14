# H2 precision under baselines calibrated to the real smoke: probit-normal fit to Qwen3's clean successes on the
# 20 G-T prefixes (13 of 20 at 6/6), author baseline at least as high (253 of 310 sites come from traces that
# ended correct). Simulates the §3 design (310 sites, 2 per problem, K = 6) and reports bias, SD and the share of
# runs whose estimate clears 1.96 SD, for gaps of 0, 0.2 and 0.3 probit at two harm sizes.
#   python src/neusym/h2_power.py --out results/neusym/gc/h2_power_calibrated.json
import argparse, json, os, sys

import numpy as np
from scipy import optimize, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harm as H  # noqa: E402

GT = [6, 6, 6, 6, 6, 6, 5, 6, 0, 6, 6, 6, 6, 6, 0, 5, 6, 4, 1, 3]


def calibrate(y, K=6):
    x, w = np.polynomial.hermite_e.hermegauss(40)
    w = w / w.sum()
    def nll(t):
        mu, s = t[0], np.exp(t[1])
        p = stats.norm.cdf(mu + s * x)[None, :]
        return -np.log((stats.binom.pmf(np.array(y)[:, None], K, p) * w).sum(1)).sum()
    r = optimize.minimize(nll, [1.0, 0.0], method="Nelder-Mead")
    return float(r.x[0]), float(np.exp(r.x[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--K", type=int, default=6, help="samples per prefix (12 after the Amendment 3 top-up)")
    ap.add_argument("--sites", type=int, default=310, help="sites (per author with --crossed)")
    ap.add_argument("--crossed", action="store_true",
                    help="H2x: A = 1/2 (gap on a's prefixes + gap on b's prefixes), two independent site sets")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mu_P, s_P = calibrate(GT)
    print(f"peer clean baseline: mu {mu_P:.2f}, sd {s_P:.2f} (probit)", flush=True)
    rng = np.random.default_rng(7)
    out = {"K": a.K, "sites": a.sites, "crossed": a.crossed, "reps": a.reps, "peer_calibration": {"mu": mu_P, "sd": s_P, "source": "results/neusym/smoke/gt/transplant_peer_out.jsonl"},
           "cases": []}
    for mu_M in (mu_P, mu_P + 0.5):
        for dP in (0.4, 0.8):
            for gap in (0.0, 0.2, 0.3):
                est = []
                for _ in range(a.reps):
                    one = []
                    for _ in range(2 if a.crossed else 1):
                        d = H.simulate(rng, a.sites, 2, a.K, {"M": mu_M, "P": mu_P}, {"M": dP + gap, "P": dP},
                                       {"M": s_P, "P": s_P})
                        one.append(H.fit(d[:, 1], d[:, 2], a.K)["delta"] - H.fit(d[:, 3], d[:, 4], a.K)["delta"])
                    est.append(np.mean(one))
                est = np.array(est)
                row = {"mu_M": round(mu_M, 2), "delta_P": dP, "gap": gap, "mean": round(float(est.mean()), 4),
                       "bias": round(float(est.mean() - gap), 4), "sd": round(float(est.std()), 4),
                       "share_detected": round(float(np.mean(est - 1.96 * est.std() > 0)), 3)}
                out["cases"].append(row)
                print(json.dumps(row), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
