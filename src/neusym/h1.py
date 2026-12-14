# H1 from E2 (author), E3 (peer) and E3c (author at T 1.0 from text, the anchor): one logged run
#   lambda^2 by the bivariate probit (biprobit.py), problem-cluster bootstrap; decision rules of pre-registration §4
#   on lambda^2 with the 0.5 line; anchor contrast lambda^2(anchor) - lambda^2(peer) on the same resamples;
#   both-mixed stratum (problems where the peer's own 6 sources give 1-5 correct) must agree in direction;
#   D_M, D_P and the reference ratio (shared.py) reported beside it
#   python src/neusym/h1.py --e2 e2.jsonl --e2-out e2_out.jsonl --e3-out e3_out.jsonl [--e3c-out e3c_out.jsonl]
#       [--peer-sources e13 sources.jsonl] --out h1.json
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import biprobit as BP  # noqa: E402
import shared as SH  # noqa: E402

K = 6


def outcomes(path, strip=""):
    out = {}
    for r in map(json.loads, open(path)):
        pid = r["prefix_id"]
        pid = pid[len(strip):] if strip and pid.startswith(strip) else pid
        assert len(r["samples"]) == K, pid
        out[pid] = np.array([bool(s["correct"]) for s in sorted(r["samples"], key=lambda s: s["sample_idx"])], float)
    return out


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


def reading(lo, hi):
    if lo > 0.5:
        return "predominantly shared"
    if hi < 0.5:
        return "below the 0.5 product threshold"
    return "inconclusive"


def boot(g, YM, YP, YA=None, B=2000, seed=0):
    fP = BP.fit(g, YM.sum(1), YP.sum(1), ratio_slope=True)
    fA = BP.fit(g, YM.sum(1), YA.sum(1), ratio_slope=True) if YA is not None else None
    probs = np.unique(g)
    rows = {p: np.flatnonzero(g == p) for p in probs}
    rng = np.random.default_rng(seed)
    lp, la = [], []
    for _ in range(B):
        pick = rng.choice(probs, len(probs))
        idx = np.concatenate([rows[p] for p in pick])
        gg = np.concatenate([np.full(len(rows[p]), j) for j, p in enumerate(pick)])
        lp.append(BP.fit(gg, YM[idx].sum(1), YP[idx].sum(1), fP["x"], ratio_slope=True)["lambda"])
        if fA:
            la.append(BP.fit(gg, YM[idx].sum(1), YA[idx].sum(1), fA["x"], ratio_slope=True)["lambda"])
    sq = lambda v: np.sign(v) * np.asarray(v) ** 2
    out = {"peer": {**{k: v for k, v in fP.items() if k != "x"},
                    "lambda2_ci": list(map(float, np.percentile(sq(lp), [2.5, 97.5]))),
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


def main():
    ap = argparse.ArgumentParser()
    for k in ("e2", "e2-out", "e3-out", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--e3c-out")
    ap.add_argument("--peer-sources")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    prefixes = list(map(json.loads, open(a.e2)))
    M, P = outcomes(a.e2_out), outcomes(a.e3_out, "e3/")
    A = outcomes(a.e3c_out, "e3c/") if a.e3c_out else None
    if A:
        prefixes = [p for p in prefixes if p["prefix_id"] in A]
    g, YM, YP, probs = arrays(prefixes, M, P)
    YA = np.stack([A[p["prefix_id"]] for p in prefixes if p["prefix_id"] in M and p["prefix_id"] in P
                   and p["problem_id"] in set(probs)]) if A else None
    res = {"n_problems": len(probs), "n_prefixes": len(g), "D_M": SH.d_hat(g, YM), "D_P": SH.d_hat(g, YP),
           **boot(g, YM, YP, YA, a.boot)}
    lo, hi = res["peer"]["lambda2_ci"]
    res["reading"] = reading(lo, hi)
    if res["reading"].startswith("below") and "anchor" in res:
        res["attribution"] = "author" if res["anchor"]["minus_peer_ci"][0] > 0 else "open"
    rng = np.random.default_rng(1)
    res["descriptive_ratio"] = SH.estimate(g, YM, YP, rng)
    if a.peer_sources:
        keep = both_mixed(a.peer_sources)
        sel = np.array([probs[j] in keep for j in g])
        gs = np.unique(g[sel], return_inverse=True)[1]
        f = BP.fit(gs, YM[sel].sum(1), YP[sel].sum(1), ratio_slope=True)
        res["both_mixed"] = {"n_problems": int(gs.max() + 1), "lambda2": f["lambda2"],
                             "agrees": (f["lambda2"] > 0.5) == (res["peer"]["lambda2"] > 0.5)}
        res["share_peer_ceiling"] = float(np.mean([YP[g == j].mean() == 1 for j in np.unique(g)]))
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "descriptive_ratio"}, indent=1, default=float))


if __name__ == "__main__":
    main()
