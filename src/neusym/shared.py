# H1 (pre-registration §4): peer-reachable share of the author's ceiling
#   rho2      T1 T2 / (T3 T4) over disjoint halves, both products averaged over the 10 balanced 3+3 splits
#             T1 = sum S(A_M, A_P), T2 = sum S(B_M, B_P), T3 = sum S(A_M, B_M), T4 = sum S(A_P, B_P)
#   reference rho2 under one shared latent: r_k = F(a_kp + b_k z), F probit-normal / logit-normal / probit-t3;
#             a_kp matches each problem's mean (add-0.5), b_k matches D_k; bias-corrected as
#             2 ref - mean ref refitted on 10 datasets simulated from the fitted shared model
#   rho2_rel = rho2 / ref_bc
# check (G-C): python src/neusym/shared.py sim [--reps 200]
import argparse, itertools, json

import numpy as np
from scipy import optimize, stats
from scipy.special import expit, ndtr

K = 6
VARIANTS = ("rho2_rel", "rel_raw", "rel_matched")
SPLITS = [s for s in itertools.combinations(range(K), K // 2) if 0 in s]


def splits(k):
    return SPLITS if k == K else [s for s in itertools.combinations(range(k), k // 2) if 0 in s]
GRID = (np.arange(160) + 0.5) / 160
REFS = {
    "probit-normal": (ndtr, stats.norm.ppf(GRID)),
    "logit-normal": (expit, stats.norm.ppf(GRID)),
    "probit-t3": (ndtr, stats.t.ppf(GRID, 3) / np.sqrt(3)),
}


def wsum(g, x, y, n):
    # sum over problems of within-problem sums of products
    mx = np.bincount(g, x, n) / np.bincount(g, None, n)
    my = np.bincount(g, y, n) / np.bincount(g, None, n)
    return float(((x - mx[g]) * (y - my[g])).sum())


def halves(Y, s):
    o = [j for j in range(Y.shape[1]) if j not in s]
    return Y[:, list(s)].mean(1), Y[:, o].mean(1)


def rho2(g, YM, YP):
    n = g.max() + 1
    num = den = 0.0
    S = splits(YM.shape[1])
    for s in S:
        AM, BM = halves(YM, s)
        AP, BP = halves(YP, s)
        num += wsum(g, AM, AP, n) * wsum(g, BM, BP, n)
        den += wsum(g, AM, BM, n) * wsum(g, AP, BP, n)
    return num / den, num / len(S), den / len(S)


def d_hat(g, Y):
    n = g.max() + 1
    k = Y.shape[1]
    fixed = np.mean([wsum(g, *halves(Y, s), n) for s in splits(k)])
    r = Y.mean(1)
    w = k / (k - 1) * r * (1 - r)
    m = np.bincount(g, None, n)
    return fixed / (fixed + float(((m - 1) * np.bincount(g, w, n) / m).sum()))


def solve_a(F, z, b, rbar):
    if F is ndtr and np.allclose(z, stats.norm.ppf(GRID)):
        return stats.norm.ppf(rbar) * np.sqrt(1 + b ** 2)
    lo, hi = np.full(len(rbar), -20.0), np.full(len(rbar), 20.0)
    for _ in range(36):
        mid = (lo + hi) / 2
        up = F(mid[:, None] + b * z[None, :]).mean(1) < rbar
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return (lo + hi) / 2


def fit_ref(g, YM, YP, ref):
    F, z = REFS[ref]
    n = g.max() + 1
    m = np.bincount(g, None, n)
    w = m - 1
    out = {}
    for k, Y in (("M", YM), ("P", YP)):
        rbar = (np.bincount(g, Y.sum(1), n) + .5) / (Y.shape[1] * m + 1)
        D = d_hat(g, Y)
        tot = (w * rbar * (1 - rbar)).sum()

        def implied(b):
            a = solve_a(F, z, b, rbar)
            return (w * F(a[:, None] + b * z[None, :]).var(1)).sum() / tot

        b = 0.01 if D <= implied(0.01) else 15.0 if D >= implied(15.0) else optimize.brentq(
            lambda b: implied(b) - D, 0.01, 15.0, xtol=1e-3)
        out[k] = (solve_a(F, z, b, rbar), b)
    (aM, bM), (aP, bP) = out["M"], out["P"]
    rM, rP = F(aM[:, None] + bM * z[None, :]), F(aP[:, None] + bP * z[None, :])
    cov = (w * ((rM - rM.mean(1, keepdims=True)) * (rP - rP.mean(1, keepdims=True))).mean(1)).sum()
    return cov ** 2 / ((w * rM.var(1)).sum() * (w * rP.var(1)).sum()), out


def draw(rng, g, a, b, F, ref):
    zz = rng.standard_normal(len(g)) if ref != "probit-t3" else rng.standard_t(3, len(g)) / np.sqrt(3)
    return {k: (rng.random((len(g), K)) < F(a[k][0][g] + a[k][1] * zz)[:, None]).astype(float) for k in ("M", "P")}


def ref_bc(rng, g, YM, YP, ref, n_sim=10):
    # returns (bias-corrected reference, raw reference, mean rho2 estimated on data simulated from the fitted
    # shared model: the estimator's own expectation under full sharing, "like with like")
    r0, fitted = fit_ref(g, YM, YP, ref)
    F = REFS[ref][0]
    sims, matched = [], []
    for _ in range(n_sim):
        d = draw(rng, g, fitted, None, F, ref)
        sims.append(fit_ref(g, d["M"], d["P"], ref)[0])
        matched.append(rho2(g, d["M"], d["P"])[0])
    return 2 * r0 - np.mean(sims), r0, float(np.mean(matched))


def estimate(g, YM, YP, rng, refs=REFS):
    r, _, _ = rho2(g, YM, YP)
    out = {"rho2": r, "D_M": d_hat(g, YM), "D_P": d_hat(g, YP)}
    for ref in refs:
        bc, raw, matched = ref_bc(rng, g, YM, YP, ref)
        out[ref] = {"ref": raw, "ref_bc": bc, "ref_matched": matched, "rho2_rel": r / bc, "rel_raw": r / raw,
                    "rel_matched": r / matched}
    return out


def world(rng, n_prob, m, gap, lam, slope_sd, bM, bP, big=False):
    # truth: one problem effect per prefix z (author) and lam z + sqrt(1 - lam^2) e (peer), probit links
    q = rng.uniform(0.15, 0.85, n_prob)
    aM = stats.norm.ppf(q) * np.sqrt(1 + bM ** 2)
    aP = aM + gap
    sM = bM * np.exp(rng.normal(0, slope_sd, n_prob)) if slope_sd else np.full(n_prob, bM)
    sP = bP * np.exp(rng.normal(0, slope_sd, n_prob)) if slope_sd else np.full(n_prob, bP)
    mm = np.full(n_prob, m) if not big else np.full(n_prob, 400)
    if not big:
        mm = rng.choice([2, 3, 4, 4, 4], n_prob)
    g = np.repeat(np.arange(n_prob), mm)
    z = rng.standard_normal(len(g))
    zP = lam * z + np.sqrt(1 - lam ** 2) * rng.standard_normal(len(g))
    rM, rP = stats.norm.cdf(aM[g] + sM[g] * z), stats.norm.cdf(aP[g] + sP[g] * zP)
    return g, rM, rP


def true_rel(seed, **kw):
    # population rho2 under lam divided by the same world's rho2 at lam = 1, from 400 prefixes per problem
    out = []
    for lam in (kw["lam"], 1.0):
        rng = np.random.default_rng(seed)
        g, rM, rP = world(rng, 168, 0, kw["gap"], lam, kw["slope_sd"], kw["bM"], kw["bP"], big=True)
        n = g.max() + 1
        out.append(wsum(g, rM, rP, n) ** 2 / (wsum(g, rM, rM, n) * wsum(g, rP, rP, n)))
    return out[0] / out[1]


def sim(reps, seed=0, cases=None):
    cases = cases or [dict(gap=gap, lam=1.0, slope_sd=0, bM=0.9, bP=0.9) for gap in (0, 0.6, 1.2)]
    cases = cases if len(cases) != 3 else cases + [dict(gap=0.6, lam=0.8, slope_sd=0, bM=0.9, bP=0.9), dict(gap=0.6, lam=1.0, slope_sd=0.4, bM=0.9, bP=0.9),
              dict(gap=0.6, lam=1.0, slope_sd=0, bM=0.9, bP=0.55), dict(gap=0.6, lam=0.8, slope_sd=0.4, bM=0.9, bP=0.55)]
    res = []
    for c in cases:
        truth = true_rel(seed + 99, **c)
        rng = np.random.default_rng(seed)
        est, Ds = {(r, v): [] for r in REFS for v in VARIANTS}, []
        for _ in range(reps):
            g, rM, rP = world(rng, 168, 0, **c)
            YM = (rng.random((len(g), K)) < rM[:, None]).astype(float)
            YP = (rng.random((len(g), K)) < rP[:, None]).astype(float)
            e = estimate(g, YM, YP, rng)
            Ds.append((e["D_M"], e["D_P"]))
            for r in REFS:
                for v in VARIANTS:
                    est[r, v].append(e[r][v])
        tol = 0.05 if c["lam"] == 1.0 else 0.07
        row = {**c, "truth": round(truth, 4), "D_M": round(float(np.mean(Ds, 0)[0]), 3),
               "D_P": round(float(np.mean(Ds, 0)[1]), 3),
               **{f"{r}|{v}": {"mean": round(float(np.mean(x)), 4), "sd": round(float(np.std(x)), 4),
                             "pass": bool(abs(np.mean(x) - truth) <= tol)} for (r, v), x in est.items()}}
        res.append(row)
        print(json.dumps(row), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sim"])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out")
    a = ap.parse_args()
    res = sim(a.reps)
    for v in VARIANTS:
        print(v, "G-C", "PASS" if all(r[f"{k}|{v}"]["pass"] for r in res for k in REFS) else "FAIL")
    ok = {v: all(r[f"{k}|{v}"]["pass"] for r in res for k in REFS) for v in VARIANTS}
    if a.out:
        json.dump({"reps": a.reps, "cases": res, "pass": ok}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
