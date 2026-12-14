# H1 by a bivariate-probit random-effects model (pre-registration §4, the path after the ratio's G-C):
#   prefix i of problem p, continuer k in {M, P}: y_ki ~ Binomial(K, Phi(a_kp + b_k z_ki))
#   (a_Mp, a_Pp) ~ N((mu_M, mu_P), tau, kappa) across problems; (z_Mi, z_Pi) ~ N(0, 1, lambda) across prefixes
#   lambda = correlation of the two models' prefix effects within problems; lambda^2 is the share of the
#   author's prefix-driven variation the peer's tracks, on the latent scale (baseline gaps are in a, the link in Phi)
#   marginal ML: Gauss-Hermite over (a, z), exact gradients (jax), L-BFGS; problem-cluster bootstrap for intervals
#   bootstrap draws enter as integer weights on the original problems (cluster_weights), never as duplicated rows:
#   the likelihood is the same, and the arrays keep one shape, so jax compiles once instead of once per draw
# check (G-C): python src/neusym/biprobit.py sim [--reps 100]
import argparse, json, os, sys
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jax.scipy.stats import norm as jnorm
from scipy import optimize

jax.config.update("jax_enable_x64", True)
K = 6
NA, NZ = 8, 10


def gh(n):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return jnp.asarray(x), jnp.asarray(np.log(w / w.sum()))


UA, LWA = gh(NA)
VZ, LWZ = gh(NZ)


def unpack(t):
    muM, muP, ltM, ltP, akap, lbM, lbP, alam = t
    return muM, muP, jnp.exp(ltM), jnp.exp(ltP), jnp.tanh(akap), jnp.exp(lbM), jnp.exp(lbP), jnp.tanh(alam)


def logbin(y, eta):
    lp, lq = jnorm.logcdf(eta), jnorm.logcdf(-eta)
    return y * lp + (K - y) * lq


@partial(jax.jit, static_argnums=(4,))
def nll(t, g, yM, yP, n_prob, w):
    muM, muP, tM, tP, kap, bM, bP, lam = unpack(t)
    u1, u2 = UA[:, None], UA[None, :]
    aM = muM + tM * u1 + 0 * u2                                   # (a, a)
    aP = muP + tP * (kap * u1 + jnp.sqrt(1 - kap ** 2) * u2)      # (a, a)
    v1, v2 = VZ[:, None], VZ[None, :]
    zM = v1 + 0 * v2                                              # (z, z)
    zP = lam * v1 + jnp.sqrt(1 - lam ** 2) * v2                   # (z, z)
    lM = logbin(yM[:, None, None, None, None], aM[None, :, :, None, None] + bM * zM[None, None, None, :, :])
    lP = logbin(yP[:, None, None, None, None], aP[None, :, :, None, None] + bP * zP[None, None, None, :, :])
    lw = LWZ[:, None] + LWZ[None, :]
    inner = logsumexp(lM + lP + lw[None, None, None], axis=(3, 4))  # (i, a, a)
    per_prob = jax.ops.segment_sum(inner, g, num_segments=n_prob)    # (p, a, a)
    lwa = LWA[:, None] + LWA[None, :]
    return -(w * logsumexp(per_prob + lwa[None], axis=(1, 2))).sum()


grad = jax.jit(jax.grad(nll), static_argnums=(4,))

NE = 5
UE, LWE = gh(NE)


@partial(jax.jit, static_argnums=(4,))
def nll_rs(t, g, yM, yP, n_prob, w):
    # as nll, plus a problem-level random effect e ~ N(0, 1) on the slope ratio: b_Mp = b_M exp(-s e / 2),
    # b_Pp = b_P exp(s e / 2); lambda stays the within-problem correlation of the prefix effects
    muM, muP, tM, tP, kap, bM, bP, lam = unpack(t[:8])
    sd = jnp.exp(t[8])
    u1, u2 = UA[:, None], UA[None, :]
    aM = (muM + tM * u1 + 0 * u2)[:, :, None]
    aP = (muP + tP * (kap * u1 + jnp.sqrt(1 - kap ** 2) * u2))[:, :, None]
    bMe = (bM * jnp.exp(-sd * UE / 2))[None, None, :]
    bPe = (bP * jnp.exp(sd * UE / 2))[None, None, :]
    v1, v2 = VZ[:, None], VZ[None, :]
    zM = v1 + 0 * v2
    zP = lam * v1 + jnp.sqrt(1 - lam ** 2) * v2
    sh = (slice(None), slice(None), slice(None), None, None)
    lM = logbin(yM[:, None, None, None, None, None], (aM + 0 * bMe)[None][(slice(None),) + sh] + (bMe[None][(slice(None),) + sh]) * zM[None, None, None, None])
    lP = logbin(yP[:, None, None, None, None, None], (aP + 0 * bPe)[None][(slice(None),) + sh] + (bPe[None][(slice(None),) + sh]) * zP[None, None, None, None])
    lw = LWZ[:, None] + LWZ[None, :]
    inner = logsumexp(lM + lP + lw[None, None, None, None], axis=(4, 5))     # (i, a, a, e)
    per_prob = jax.ops.segment_sum(inner, g, num_segments=n_prob)          # (p, a, a, e)
    lwa = LWA[:, None, None] + LWA[None, :, None] + LWE[None, None, :]
    return -(w * logsumexp(per_prob + lwa[None], axis=(1, 2, 3))).sum()


grad_rs = jax.jit(jax.grad(nll_rs), static_argnums=(4,))


def start(g, YM, YP):
    rM, rP = (YM.sum() + .5) / (K * len(YM) + 1), (YP.sum() + .5) / (K * len(YP) + 1)
    from scipy.stats import norm
    return np.array([norm.ppf(rM), norm.ppf(rP), np.log(.7), np.log(.7), 0.5, np.log(.7), np.log(.7), 0.5])


def cluster_weights(rng, n_prob):
    # one problem-cluster bootstrap draw as weights: how often each problem 0..n-1 is drawn (same rng use as
    # rng.choice(probs, len(probs)) with probs = 0..n-1)
    return np.bincount(rng.choice(np.arange(n_prob), n_prob), minlength=n_prob).astype(np.float64)


def fit(g, yM, yP, x0=None, ratio_slope=False, w=None):
    # g: problem index 0..n-1 per prefix; yM, yP: successes of K per prefix; w: weight per problem (default 1)
    g = jnp.asarray(g, dtype=jnp.int32)
    yM, yP = jnp.asarray(yM, dtype=jnp.float64), jnp.asarray(yP, dtype=jnp.float64)
    n = int(g.max()) + 1
    w = jnp.ones(n) if w is None else jnp.asarray(w, dtype=jnp.float64)
    L, G = (nll_rs, grad_rs) if ratio_slope else (nll, grad)
    f = lambda t: float(L(jnp.asarray(t), g, yM, yP, n, w))
    df = lambda t: np.asarray(G(jnp.asarray(t), g, yM, yP, n, w))
    x0 = (np.append(start(g, yM, yP), np.log(0.3)) if ratio_slope else start(g, yM, yP)) if x0 is None else x0
    bounds = [(-5, 5), (-5, 5), (-4, 2), (-4, 2), (-3.8, 3.8), (-4, 2), (-4, 2), (-3.8, 3.8)] + ([(-4, 1.5)] if ratio_slope else [])
    res = optimize.minimize(f, x0, jac=df, method="L-BFGS-B", bounds=bounds)
    muM, muP, tM, tP, kap, bM, bP, lam = [float(v) for v in unpack(jnp.asarray(res.x[:8]))]
    extra = {"slope_ratio_sd": float(np.exp(res.x[8]))} if ratio_slope else {}
    return {**extra, "lambda": lam, "lambda2": lam ** 2, "b_M": bM, "b_P": bP, "tau_M": tM, "tau_P": tP, "kappa": kap,
            "mu_M": muM, "mu_P": muP, "ok": bool(res.success), "x": res.x}


def bootstrap(g, yM, yP, B=2000, seed=0, ratio_slope=True):
    # the registered model is the slope-ratio fit (Amendment 2); ratio_slope=False only for the G-C comparison
    est = fit(g, yM, yP, ratio_slope=ratio_slope)
    n = int(np.max(g)) + 1
    rng = np.random.default_rng(seed)
    lam = []
    for _ in range(B):
        lam.append(fit(g, yM, yP, est["x"], ratio_slope=ratio_slope, w=cluster_weights(rng, n))["lambda"])
    lam = np.array(lam)
    return {**{k: v for k, v in est.items() if k != "x"}, "lambda_ci": list(np.percentile(lam, [2.5, 97.5])),
            "lambda2_ci": list(np.percentile(lam ** 2 * np.sign(lam), [2.5, 97.5]))}


def sim(reps, seed=0, cases=None, out=None, ratio_slope=False):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import shared as SH
    cases = cases or [dict(gap=g, lam=1.0, slope_sd=0, bM=0.9, bP=0.9) for g in (0, 0.6, 1.2)] + [
        dict(gap=0.6, lam=0.8, slope_sd=0, bM=0.9, bP=0.9), dict(gap=0.6, lam=1.0, slope_sd=0.4, bM=0.9, bP=0.9),
        dict(gap=0.6, lam=1.0, slope_sd=0, bM=0.9, bP=0.55), dict(gap=0.6, lam=0.8, slope_sd=0.4, bM=0.9, bP=0.55)]
    res = []
    for c in cases:
        rng = np.random.default_rng(seed)
        lam2 = []
        for _ in range(reps):
            g, rM, rP = SH.world(rng, 168, 0, **c)
            yM = rng.binomial(K, rM).astype(float)
            yP = rng.binomial(K, rP).astype(float)
            lam2.append(fit(g, yM, yP, ratio_slope=ratio_slope)["lambda2"])
        lam2 = np.array(lam2)
        truth = c["lam"] ** 2
        tol = 0.05 if c["lam"] == 1.0 else 0.07
        row = {**c, "truth_lambda2": truth, "mean": round(float(lam2.mean()), 4), "median": round(float(np.median(lam2)), 4),
               "sd": round(float(lam2.std()), 4), "pass": bool(abs(lam2.mean() - truth) <= tol)}
        res.append(row)
        print(json.dumps(row), flush=True)
    if out:
        json.dump({"reps": reps, "cases": res, "pass": all(r["pass"] for r in res)}, open(out, "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sim"])
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--out")
    ap.add_argument("--ratio-slope", action="store_true")
    a = ap.parse_args()
    res = sim(a.reps, out=a.out, ratio_slope=a.ratio_slope)
    print("G-C", "PASS" if all(r["pass"] for r in res) else "FAIL")


if __name__ == "__main__":
    main()
