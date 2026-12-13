# stress test of the bivariate probit beyond G-C: the real E2 design (problems and prefixes per problem from
# results/neusym/runs/e2.jsonl.gz), worlds the model gets wrong (logit link, t3 prefix effects, intercept
# correlation < 1, problem-varying slopes shared or independent across models, peer near ceiling), bias of
# lambda^2 and coverage of a Wald interval on atanh(lambda) (Hessian from jax)
#   python src/neusym/biprobit_stress.py [--reps 100] --out results/neusym/gc/h1_stress.json
import argparse, gzip, json, os, sys

import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import expit
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import biprobit as BP  # noqa: E402

K = 6
ROOT = os.path.dirname(os.path.dirname(HERE))


def design():
    rows = [json.loads(l) for l in gzip.open(f"{ROOT}/results/neusym/runs/e2.jsonl.gz", "rt")]
    probs = sorted({r["problem_id"] for r in rows}, key=int)
    idx = {p: j for j, p in enumerate(probs)}
    return np.array([idx[r["problem_id"]] for r in rows])


def world(rng, g, lam=1.0, gap=0.6, kappa=1.0, link="probit", z="normal", slope_sd=0.0, slopes="independent",
          bM=0.9, bP=0.9, tau=0.8):
    n = g.max() + 1
    aM = rng.normal(0, tau, n)
    aP = kappa * aM + np.sqrt(1 - kappa ** 2) * rng.normal(0, tau, n) + gap
    sM = np.exp(rng.normal(0, slope_sd, n)) if slope_sd else np.ones(n)
    sP = (sM if slopes == "shared" else np.exp(rng.normal(0, slope_sd, n))) if slope_sd else np.ones(n)
    draw = (lambda m: rng.standard_normal(m)) if z == "normal" else (lambda m: rng.standard_t(3, m) / np.sqrt(3))
    z1, z2 = draw(len(g)), draw(len(g))
    zM, zP = z1, lam * z1 + np.sqrt(1 - lam ** 2) * z2
    F = norm.cdf if link == "probit" else (lambda x: expit(1.7 * x))
    rM, rP = F(aM[g] + bM * sM[g] * zM), F(aP[g] + bP * sP[g] * zP)
    return rng.binomial(K, rM).astype(float), rng.binomial(K, rP).astype(float)


def wald(g, yM, yP, x):
    gj, yMj, yPj = jnp.asarray(g, dtype=jnp.int32), jnp.asarray(yM), jnp.asarray(yP)
    H = np.asarray(jax.hessian(BP.nll)(jnp.asarray(x), gj, yMj, yPj, int(g.max()) + 1))
    try:
        se = float(np.sqrt(np.linalg.inv(H)[7, 7]))
    except np.linalg.LinAlgError:
        return None
    return np.tanh(x[7] - 1.96 * se), np.tanh(x[7] + 1.96 * se)


CASES = [
    dict(name="baseline", lam=1.0),
    dict(name="partial 0.8", lam=0.8),
    dict(name="partial 0.6", lam=0.6),
    dict(name="none 0.0", lam=0.0),
    dict(name="big gap 1.2", lam=1.0, gap=1.2),
    dict(name="peer near ceiling", lam=0.8, gap=1.8),
    dict(name="kappa 0.6", lam=0.8, kappa=0.6),
    dict(name="flatter peer", lam=0.8, bP=0.55),
    dict(name="logit link", lam=0.8, link="logit"),
    dict(name="t3 prefix effects", lam=0.8, z="t3"),
    dict(name="slopes shared sd .4", lam=1.0, slope_sd=0.4, slopes="shared"),
    dict(name="slopes independent sd .4", lam=1.0, slope_sd=0.4),
    dict(name="slopes independent sd .4, lam .8", lam=0.8, slope_sd=0.4),
    dict(name="everything", lam=0.8, gap=1.2, kappa=0.6, link="logit", z="t3", slope_sd=0.4, bP=0.55),
]


def coverage(g, kw, reps, B, seed=0):
    # coverage of the confirmatory interval: problem-cluster percentile bootstrap of lambda^2
    rng = np.random.default_rng(seed)
    probs = np.unique(g)
    at = {p: np.flatnonzero(g == p) for p in probs}
    hits, lows = [], []
    truth = kw["lam"] ** 2
    for _ in range(reps):
        yM, yP = world(rng, g, **kw)
        f = BP.fit(g, yM, yP)
        lam = []
        for _ in range(B):
            pick = rng.choice(probs, len(probs))
            idx = np.concatenate([at[p] for p in pick])
            gg = np.concatenate([np.full(len(at[p]), j) for j, p in enumerate(pick)])
            lam.append(BP.fit(gg, yM[idx], yP[idx], f["x"])["lambda"])
        sq = np.sign(lam) * np.square(lam)
        lo, hi = np.percentile(sq, [2.5, 97.5])
        hits.append(lo <= truth <= hi or (truth == 1.0 and hi >= 0.99))
        lows.append(lo)
    return {"coverage": float(np.mean(hits)), "mean_lower": float(np.mean(lows)), "reps": reps, "B": B}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage", action="store_true", help="bootstrap coverage on baseline, partial 0.8, everything")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--ratio-slope", action="store_true")
    ap.add_argument("--cases", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = design()
    if a.coverage:
        res = []
        for c in CASES:
            if c["name"] in ("baseline", "partial 0.8", "partial 0.6", "everything"):
                kw = {k: v for k, v in c.items() if k != "name"}
                row = {**c, **coverage(g, kw, a.reps, a.boot)}
                res.append(row)
                print(json.dumps(row), flush=True)
        json.dump({"cases": res}, open(a.out, "w"), indent=1)
        return
    res = []
    for c in CASES:
        if a.cases and c["name"] not in a.cases.split(","):
            continue
        kw = {k: v for k, v in c.items() if k != "name"}
        rng = np.random.default_rng(0)
        est, cover, width = [], [], []
        for _ in range(a.reps):
            yM, yP = world(rng, g, **kw)
            f = BP.fit(g, yM, yP, ratio_slope=a.ratio_slope)
            est.append(f["lambda2"] * np.sign(f["lambda"]))
            ci = None if a.ratio_slope else wald(g, yM, yP, f["x"])
            if ci:
                cover.append(ci[0] <= kw["lam"] <= ci[1] or (kw["lam"] == 1.0 and ci[1] > 0.99))
                width.append(ci[1] - ci[0])
        est = np.array(est)
        truth = kw["lam"] ** 2
        tol = 0.05 if kw["lam"] == 1.0 else 0.07
        row = {**c, "truth_lambda2": truth, "mean": round(float(est.mean()), 4), "sd": round(float(est.std()), 4),
               "bias": round(float(est.mean() - truth), 4), "pass": bool(abs(est.mean() - truth) <= tol),
               "wald_coverage": round(float(np.mean(cover)), 3) if cover else None,
               "wald_width_lambda": round(float(np.mean(width)), 3) if width else None}
        res.append(row)
        print(json.dumps(row), flush=True)
    json.dump({"reps": a.reps, "n_prefixes": len(g), "n_problems": int(g.max() + 1), "cases": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
