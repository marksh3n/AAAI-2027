# latent harm of an edit for one continuing model (pre-registration §3):
#   y_sv ~ Binomial(K, Phi(mu + u_s - delta * edited_v)), u_s ~ N(0, sigma^2), one intercept per site
#   marginal ML by Gauss-Hermite (30 nodes); delta_M - delta_P by a problem-cluster bootstrap of both fits
#   phi = 1 - sum r(edited) / sum r(clean) beside it
# check (G-C): python src/neusym/harm.py sim [--reps 200]
import argparse, json, sys

import numpy as np
from scipy import optimize, stats
from scipy.special import gammaln

NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(30)
WEIGHTS = WEIGHTS / WEIGHTS.sum()


def nll(theta, y_c, y_e, K):
    mu, delta, log_s = theta
    u = np.exp(log_s) * NODES
    pc = stats.norm.cdf(mu + u)[None, :].clip(1e-12, 1 - 1e-12)
    pe = stats.norm.cdf(mu + u - delta)[None, :].clip(1e-12, 1 - 1e-12)
    ll = (y_c[:, None] * np.log(pc) + (K - y_c)[:, None] * np.log1p(-pc)
          + y_e[:, None] * np.log(pe) + (K - y_e)[:, None] * np.log1p(-pe))
    m = ll.max(1, keepdims=True)
    return -(m[:, 0] + np.log(np.exp(ll - m) @ WEIGHTS)).sum()


def fit(y_c, y_e, K):
    y_c, y_e = np.asarray(y_c, float), np.asarray(y_e, float)
    r_c, r_e = (y_c.sum() + .5) / (K * len(y_c) + 1), (y_e.sum() + .5) / (K * len(y_e) + 1)
    x0 = [stats.norm.ppf(r_c), stats.norm.ppf(r_c) - stats.norm.ppf(r_e), 0.0]
    res = optimize.minimize(nll, x0, args=(y_c, y_e, K), method="L-BFGS-B",
                            bounds=[(-6, 6), (-6, 6), (np.log(0.05), np.log(5))])
    return {"mu": res.x[0], "delta": res.x[1], "sigma": float(np.exp(res.x[2])), "ok": bool(res.success)}


def phi(y_c, y_e):
    return 1 - np.sum(y_e) / np.sum(y_c)


def contrast(d, K, B=2000, seed=0):
    # d: per site rows with problem, M_clean, M_edit, P_clean, P_edit (successes of K; K an int or (K_M, K_P))
    def one(idx):
        x = d[idx]
        kM, kP = K if isinstance(K, tuple) else (K, K)
        fm, fp = fit(x[:, 1], x[:, 2], kM), fit(x[:, 3], x[:, 4], kP)
        bad = sum((not f["ok"]) or abs(f["delta"]) > 5.99 or not 0.051 < f["sigma"] < 4.99 for f in (fm, fp))
        pm, pp = phi(x[:, 1], x[:, 2]), phi(x[:, 3], x[:, 4])
        return fm["delta"] - fp["delta"], fm["delta"], fp["delta"], pm, pp, pm - pp, bad
    est = one(np.arange(len(d)))
    probs = np.unique(d[:, 0])
    rows = {p: np.flatnonzero(d[:, 0] == p) for p in probs}
    rng = np.random.default_rng(seed)
    boot = np.array([one(np.concatenate([rows[p] for p in rng.choice(probs, len(probs))])) for _ in range(B)])
    lo, hi = np.percentile(boot[:, 0], [2.5, 97.5])
    # phi_gap: the plain-loss gap on the same draws; Amendment 6 reads "author/peer pays more" only where it agrees
    return {"gap": est[0], "delta_M": est[1], "delta_P": est[2], "phi_M": est[3], "phi_P": est[4],
            "gap_ci": [lo, hi], "boot_sd": boot[:, 0].std(), "phi_gap": est[5],
            "phi_gap_ci": list(np.percentile(boot[:, 5], [2.5, 97.5])), "full_fit_flags": int(est[6]),
            "boot_fits_failed_or_at_bound": float(boot[:, 6].sum() / (2 * B))}


def simulate(rng, n_sites, per_problem, K, mu, delta, sigma, u_draw="normal"):
    n = n_sites
    prob = np.repeat(np.arange(int(np.ceil(n / per_problem))), per_problem)[:n]
    z = rng.standard_normal(prob.max() + 1)[prob] * 0.7 + rng.standard_normal(n) * 0.7
    if u_draw == "skew":
        z = (rng.exponential(1, n) - 1) * 1.0 + rng.standard_normal(prob.max() + 1)[prob] * 0.5
    cols = [prob]
    for k in ("M", "P"):
        u = sigma[k] * z / z.std()
        pc, pe = stats.norm.cdf(mu[k] + u), stats.norm.cdf(mu[k] + u - delta[k])
        cols += [rng.binomial(K, pc), rng.binomial(K, pe)]
    return np.column_stack(cols).astype(float)


def sim(reps, K=6, n_sites=290, per_problem=2, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for name, dM, dP, gaps in [("equal delta 0.4", .4, .4, (0, .5, 1.0)), ("true gap 0.2", .5, .3, (0, .5, 1.0))]:
        for g in gaps:
            for u_draw in ("normal", "skew"):
                mu = {"M": 0.6, "P": 0.6 + g}
                est = []
                for _ in range(reps):
                    d = simulate(rng, n_sites, per_problem, K, mu, {"M": dM, "P": dP}, {"M": 1.0, "P": 1.0}, u_draw)
                    est.append(fit(d[:, 1], d[:, 2], K)["delta"] - fit(d[:, 3], d[:, 4], K)["delta"])
                est = np.array(est)
                truth = dM - dP
                out.append({"case": name, "intercept_gap": g, "u": u_draw, "truth": truth,
                            "mean_est": round(float(est.mean()), 4), "bias": round(float(est.mean() - truth), 4),
                            "sd": round(float(est.std()), 4), "pass": bool(abs(est.mean() - truth) <= 0.05)})
                print(json.dumps(out[-1]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sim"])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out")
    a = ap.parse_args()
    res = sim(a.reps)
    ok = all(r["pass"] for r in res)
    print("G-C", "PASS" if ok else "FAIL")
    if a.out:
        json.dump({"reps": a.reps, "cases": res, "pass": ok}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
