# H1 from E2 (author), E3 (peer) and E3c (author at T 1.0 from text, the anchor): one logged run
#   lambda^2 by the bivariate probit (biprobit.py), problem-cluster bootstrap; decision rules of pre-registration §4
#   on lambda^2 with the 0.5 line; anchor contrast lambda^2(anchor) - lambda^2(peer) on the same resamples;
#   both-mixed stratum (problems where the peer's own 6 sources give 1-5 correct) must agree in direction;
#   D_M, D_P and the reference ratio (shared.py) reported beside it
#   python src/neusym/h1.py --e2 e2.jsonl --e2-out e2_out.jsonl --e3-out e3_out.jsonl [--e3c-out e3c_out.jsonl]
#       [--peer-sources e13 sources.jsonl] [--fixed-slope] [--time-limit 7200] --out h1.json
#   progress goes to stderr every 10 bootstrap rounds; past --time-limit seconds the bootstrap stops early and
#   the output says so (boot_rounds, boot_truncated); a truncated run is not a confirmatory result
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import biprobit as BP  # noqa: E402
import shared as SH  # noqa: E402

K = 6


def outcomes(paths, strip=""):
    # comma-separated files are pooled per prefix (a top-up run uses prefix ids "k2/<id>", hence fresh seeds)
    out = {}
    for path in paths.split(","):
        for r in map(json.loads, open(path)):
            pid = r["prefix_id"]
            pid = pid[len(strip):] if strip and pid.startswith(strip) else pid
            pid = pid[3:] if pid.startswith("k2/") else pid
            out.setdefault(pid, []).extend(bool(s["correct"]) for s in sorted(r["samples"], key=lambda s: s["sample_idx"]))
    return {k: np.array(v, float) for k, v in out.items()}


def set_k(*dicts):
    global K
    ks = {len(v) for d in dicts if d for v in d.values()}
    assert len(ks) == 1, f"unequal samples per prefix: {sorted(ks)}"
    K = BP.K = ks.pop()


def arrays(prefixes, M, P):
    rows = [p for p in prefixes if p["prefix_id"] in M and p["prefix_id"] in P]
    probs = sorted({p["problem_id"] for p in rows}, key=int)
    idx = {q: j for j, q in enumerate(probs)}
    g = np.array([idx[p["problem_id"]] for p in rows])
    keep = np.bincount(g)[g] >= 2
    rows = [r for r, k in zip(rows, keep) if k]
    probs = sorted({p["problem_id"] for p in rows}, key=int)
    idx = {q: j for j, q in enumerate(probs)}
    g = np.array([idx[p["problem_id"]] for p in rows])
    YM = np.stack([M[p["prefix_id"]] for p in rows])
    YP = np.stack([P[p["prefix_id"]] for p in rows])
    return g, YM, YP, probs


def d_bounds(g, YM, YP, B=2000, seed=2):
    # problem-cluster bootstrap of D_M and D_P for §4's precondition (lower bounds >= 0.15)
    n = g.max() + 1
    at = [np.flatnonzero(g == j) for j in range(n)]
    rng = np.random.default_rng(seed)
    bm, bp = [], []
    for _ in range(B):
        pick = rng.choice(n, n)
        idx = np.concatenate([at[j] for j in pick])
        gg = np.concatenate([np.full(len(at[j]), i) for i, j in enumerate(pick)])
        bm.append(SH.d_hat(gg, YM[idx]))
        bp.append(SH.d_hat(gg, YP[idx]))
    return list(map(float, np.percentile(bm, [2.5, 97.5]))), list(map(float, np.percentile(bp, [2.5, 97.5])))


def reading(lo, hi):
    if lo > 0.5:
        return "predominantly shared"
    if hi < 0.5:
        return "below the 0.5 product threshold"
    return "inconclusive"


def draws(n, B, seed=0):
    # the bootstrap draws as weights per problem, in order: any split of these rows across workers gives the same
    # draws as one sequential run
    rng = np.random.default_rng(seed)
    return np.stack([BP.cluster_weights(rng, n) for _ in range(B)])


def fit_chunk(args):
    # one worker's share: lambda for the peer (and the anchor) on each weight row, each fit started at the full-data fit
    g, yM, yP, yA, xP, xA, W, rs, k = args
    BP.K = k
    # failed fits are counted, not dropped: the interval is over all draws as registered (Amendment 6 reports the count)
    fp = [BP.fit(g, yM, yP, xP, ratio_slope=rs, w=w) for w in W]
    fa = [BP.fit(g, yM, yA, xA, ratio_slope=rs, w=w) for w in W] if yA is not None else []
    return [f["lambda"] for f in fp], [f["lambda"] for f in fa], sum(not f["ok"] for f in fp + fa)


def boot(g, YM, YP, YA=None, B=2000, seed=0, ratio_slope=True, time_limit=None, log=sys.stderr, workers=1,
         lambdas=None, mapper=None, chunk_rounds=20):
    # g must index problems 0..n-1 (arrays() gives that); each draw is a weight per problem (biprobit.cluster_weights)
    # workers > 1: chunks in parallel processes; mapper: any map over chunks (Modal's .map in scripts/h1boot_modal.py)
    rs = ratio_slope
    fP = BP.fit(g, YM.sum(1), YP.sum(1), ratio_slope=rs)
    fA = BP.fit(g, YM.sum(1), YA.sum(1), ratio_slope=rs) if YA is not None else None
    n = int(g.max()) + 1
    W = draws(n, B, seed)
    yA = YA.sum(1) if fA else None
    xA = fA["x"] if fA else None
    t0 = time.time()
    nfail = None
    if lambdas is not None:
        lp, la = lambdas
    elif workers > 1 or mapper is not None:
        parts = np.array_split(np.arange(B), max(1, -(-B // chunk_rounds)) if mapper else workers * 4)
        jobs = [(g, YM.sum(1), YP.sum(1), yA, fP["x"], xA, W[i], rs, K) for i in parts if len(i)]
        lp, la, nfail = [], [], 0
        ex = None
        if mapper is None:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            ex = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))
            mapper = lambda js: ex.map(fit_chunk, js)
        for r in mapper(jobs):
            lp += r[0]
            la += r[1]
            nfail += r[2] if len(r) > 2 else 0
            print(f"boot: {len(lp)}/{B} rounds, {time.time() - t0:.0f}s", file=log, flush=True)
        if ex:
            ex.shutdown()
    else:
        lp, la, nfail = [], [], 0
        for b in range(B):
            if time_limit and time.time() - t0 > time_limit:
                print(f"boot: time limit {time_limit:.0f}s reached after {b} of {B} rounds", file=log, flush=True)
                break
            a_, b_, f_ = fit_chunk((g, YM.sum(1), YP.sum(1), yA, fP["x"], xA, W[b:b + 1], rs, K))
            lp += a_
            la += b_
            nfail += f_
            if (b + 1) % 10 == 0 or b + 1 == B:
                el = time.time() - t0
                print(f"boot: {b + 1}/{B} rounds, {el:.0f}s, ~{el / (b + 1) * (B - b - 1):.0f}s left", file=log, flush=True)
    sq = lambda v: np.sign(v) * np.asarray(v) ** 2

    def bc(draws, est):
        # bias-corrected percentile interval (Amendment 6: used instead of the percentile interval if the coverage
        # check finds the false "predominantly shared" rate at lambda^2 = 0.5 above 0.05)
        from scipy.stats import norm
        z0 = norm.ppf(np.clip(np.mean(draws < est), 1e-3, 1 - 1e-3))
        return list(map(float, np.percentile(draws, [100 * norm.cdf(2 * z0 - 1.96), 100 * norm.cdf(2 * z0 + 1.96)])))
    out = {"boot_rounds": len(lp), "boot_truncated": len(lp) < B, "boot_fits_failed": nfail, "peer": {**{k: v for k, v in fP.items() if k != "x"},
                    "lambda2_ci": list(map(float, np.percentile(sq(lp), [2.5, 97.5]))),
                    "lambda2_ci_bc": bc(sq(lp), fP["lambda2"]),
                    "boot_at_bound": float(np.mean(np.abs(lp) > 0.998))}}
    if fA:
        d = sq(la) - sq(lp)
        out["anchor"] = {**{k: v for k, v in fA.items() if k != "x"},
                         "lambda2_ci": list(map(float, np.percentile(sq(la), [2.5, 97.5]))),
                         "boot_at_bound": float(np.mean(np.abs(la) > 0.998)),
                         "minus_peer": float(fA["lambda2"] - fP["lambda2"]),
                         "minus_peer_ci": list(map(float, np.percentile(d, [2.5, 97.5])))}
    return out


def both_mixed(peer_sources):
    k = {}
    for r in map(json.loads, open(peer_sources)):
        k[str(r["problem_id"])] = sum(bool(s["correct"]) for s in r["samples"])
    return {p for p, v in k.items() if 0 < v < 6}


def main(argv=None, mapper=None):
    ap = argparse.ArgumentParser()
    for k in ("e2", "e2-out", "e3-out", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--e3c-out")
    ap.add_argument("--peer-sources")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--ratio-slope", action="store_true", help="no-op: the slope-ratio model is the default (Amendment 2)")
    ap.add_argument("--fixed-slope", action="store_true", help="the fixed-slope model (failed G-C; diagnostics only)")
    ap.add_argument("--time-limit", type=float, help="seconds; the bootstrap stops early past it")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes for the bootstrap (same draws)")
    a = ap.parse_args(argv)
    prefixes = list(map(json.loads, open(a.e2)))
    M, P = outcomes(a.e2_out), outcomes(a.e3_out, "e3/")
    A = outcomes(a.e3c_out, "e3c/") if a.e3c_out else None
    set_k(M, P, A)
    if A:
        prefixes = [p for p in prefixes if p["prefix_id"] in A]
    g, YM, YP, probs = arrays(prefixes, M, P)
    YA = np.stack([A[p["prefix_id"]] for p in prefixes if p["prefix_id"] in M and p["prefix_id"] in P
                   and p["problem_id"] in set(probs)]) if A else None
    res = {"n_problems": len(probs), "n_prefixes": len(g), "D_M": SH.d_hat(g, YM), "D_P": SH.d_hat(g, YP),
           **boot(g, YM, YP, YA, a.boot, ratio_slope=not a.fixed_slope, time_limit=a.time_limit,
                 workers=a.workers, mapper=mapper)}
    lo, hi = res["peer"]["lambda2_ci"]
    res["D_M_ci"], res["D_P_ci"] = d_bounds(g, YM, YP)
    res["reading"] = reading(lo, hi)
    if res["D_M_ci"][0] < 0.15 or res["D_P_ci"][0] < 0.15:
        res["reading"] = "not read: a D lower bound is below 0.15 (§4 precondition)"
    if res.get("boot_truncated"):
        res["reading"] = "not read: the bootstrap stopped early (time limit)"
    if res["reading"].startswith("below") and "anchor" in res:
        res["attribution"] = "author" if res["anchor"]["minus_peer_ci"][0] > 0 else "open"
    rng = np.random.default_rng(1)
    res["descriptive_ratio"] = SH.estimate(g, YM, YP, rng)
    if a.peer_sources:
        keep = both_mixed(a.peer_sources)
        sel = np.array([probs[j] in keep for j in g])
        gs = np.unique(g[sel], return_inverse=True)[1]
        f = BP.fit(gs, YM[sel].sum(1), YP[sel].sum(1), ratio_slope=not a.fixed_slope)
        res["both_mixed"] = {"n_problems": int(gs.max() + 1), "lambda2": f["lambda2"],
                             "agrees": (f["lambda2"] > 0.5) == (res["peer"]["lambda2"] > 0.5)}
        res["share_peer_ceiling"] = float(np.mean([YP[g == j].mean() == 1 for j in np.unique(g)]))
        if not res["both_mixed"]["agrees"] and not res["reading"].startswith("not read"):
            res["reading"] += " (not robust to peer difficulty: the both-mixed stratum disagrees, §4)"
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "descriptive_ratio"}, indent=1, default=float))


if __name__ == "__main__":
    main()
