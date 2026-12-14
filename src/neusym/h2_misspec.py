# H2 under harm models other than the registered probit shift (red-team item 1, Amendment 6): does the latent gap
# delta_M - delta_P read "author pays more" when both models are harmed equally on another scale, and what does
# requiring the plain-loss gap phi_M - phi_P to agree cost in power when the probit model is right?
#   derail:  each continuation fails with probability pi regardless of the site (r_e = (1 - pi) r_c), same pi
#   mixture: a share q of sites is harmed by a probit shift D, the rest not at all, same q and D for both
#   shift:   the registered model, delta_M = delta_P + gap
# peer baseline from the G-T smoke (h2_power.calibrate); author at the same or a 0.5 higher probit baseline.
#   python src/neusym/h2_misspec.py --reps 200 --out results/neusym/gc/h2_misspec.json
import argparse, json, os, sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harm as H  # noqa: E402
import h2_power as HP  # noqa: E402


def draw(rng, n, K, mu, s, world, k):
    u = rng.normal(0, s, n)
    rc = stats.norm.cdf(mu + u)
    if world["kind"] == "derail":
        re = (1 - world["pi"]) * rc
    elif world["kind"] == "mixture":
        hit = rng.random(n) < world["q"]
        re = np.where(hit, stats.norm.cdf(mu + u - world["D"]), rc)
    else:
        re = stats.norm.cdf(mu + u - world["delta"][k])
    return rng.binomial(K, rc), rng.binomial(K, re)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--sites", type=int, default=310)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mu_P, s = HP.calibrate(HP.GT)
    worlds = [{"kind": "derail", "pi": 0.2}, {"kind": "derail", "pi": 0.4},
              {"kind": "mixture", "q": 0.3, "D": 1.5}, {"kind": "mixture", "q": 0.5, "D": 1.0},
              {"kind": "shift", "delta": {"M": 0.6, "P": 0.6}}, {"kind": "shift", "delta": {"M": 0.8, "P": 0.6}},
              {"kind": "shift", "delta": {"M": 0.9, "P": 0.6}}]
    rng = np.random.default_rng(11)
    out = {"peer_mu": mu_P, "sd": s, "sites": a.sites, "K": a.K, "reps": a.reps, "cases": []}
    for mu_M in (mu_P, mu_P + 0.5):
        for w in worlds:
            g, f = [], []
            for _ in range(a.reps):
                yMc, yMe = draw(rng, a.sites, a.K, mu_M, s, w, "M")
                yPc, yPe = draw(rng, a.sites, a.K, mu_P, s, w, "P")
                g.append(H.fit(yMc, yMe, a.K)["delta"] - H.fit(yPc, yPe, a.K)["delta"])
                f.append(H.phi(yMc, yMe) - H.phi(yPc, yPe))
            g, f = np.array(g), np.array(f)
            sig_g = g - 1.96 * g.std() > 0
            sig_f = f - 1.96 * f.std() > 0
            row = {"mu_M_minus_mu_P": round(mu_M - mu_P, 2), **{k: v for k, v in w.items() if k != "delta"},
                   **({"gap": round(w["delta"]["M"] - w["delta"]["P"], 2)} if "delta" in w else {}),
                   "delta_gap_mean": round(float(g.mean()), 4), "delta_gap_sd": round(float(g.std()), 4),
                   "phi_gap_mean": round(float(f.mean()), 4), "phi_gap_sd": round(float(f.std()), 4),
                   "author_more_delta_only": round(float(sig_g.mean()), 3),
                   "author_more_delta_and_phi_sign": round(float((sig_g & (f > 0)).mean()), 3),
                   "author_more_delta_and_phi_ci": round(float((sig_g & sig_f).mean()), 3)}
            out["cases"].append(row)
            print(json.dumps(row), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
