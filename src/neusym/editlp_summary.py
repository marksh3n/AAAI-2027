# Amendment 7 item 2: how surprising each edit is, per model.
#   python src/neusym/editlp_summary.py --author <dir> --peer <dir> --out <json> [--B 2000]
import argparse
import json

import numpy as np
from scipy.stats import rankdata, spearmanr


def sites(path):
    s = {}
    for line in open(path):
        r = json.loads(line)
        t = r["prefix_id"].split("/")[-2]
        d = s.setdefault(t, {"problem": r["problem_id"]})
        for k, v in r.items():
            if k.startswith("at_"):
                d[(r["version"], k[3:])] = (v["logp"], v["rank"])
    return s


def table(s):
    rows = {}
    for t, d in s.items():
        c, o = d.get(("consequential", "consequential")), d.get(("operand", "operand"))
        if c and o:
            rows[t] = {"problem": d["problem"], "lp_cons": c[0], "lp_op": o[0], "rank_cons": c[1], "rank_op": o[1],
                       "lp_clean_cons": d.get(("clean", "consequential"), (None,))[0],
                       "lp_clean_op": d.get(("clean", "operand"), (None,))[0]}
    return rows


def boot(rows, f, B, seed=0):
    by = {}
    for r in rows:
        by.setdefault(r["problem"], []).append(r)
    probs = list(by)
    rng = np.random.default_rng(seed)
    est = f(rows)
    draws = [f([r for p in rng.choice(probs, len(probs)) for r in by[p]]) for _ in range(B)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"est": round(float(est), 3), "ci": [round(float(lo), 3), round(float(hi), 3)]}


def summary(rows, B):
    rs = list(rows.values())
    med = lambda k: round(float(np.median([r[k] for r in rs if r[k] is not None])), 3)
    diff = lambda xs: [r["lp_cons"] - r["lp_op"] for r in xs]
    return {"sites": len(rs), "problems": len({r["problem"] for r in rs}),
            "median_logp": {k: med(k) for k in ("lp_cons", "lp_op", "lp_clean_cons", "lp_clean_op")},
            "median_rank": {k: med(k) for k in ("rank_cons", "rank_op")},
            "clean_logp_exact_zero": sum(r[k] == 0.0 for r in rs for k in ("lp_clean_cons", "lp_clean_op")),
            "cons_minus_op_mean": boot(rs, lambda x: np.mean(diff(x)), B),
            "cons_minus_op_median": boot(rs, lambda x: np.median(diff(x)), B, 1),
            "share_cons_more_surprising": round(float(np.mean([d < 0 for d in diff(rs)])), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", required=True)
    ap.add_argument("--peer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    M, P = table(sites(f"{a.author}/editlp.jsonl")), table(sites(f"{a.peer}/editlp.jsonl"))
    both = sorted(set(M) & set(P))
    gap = {t: abs(M[t]["lp_cons"] - M[t]["lp_op"]) for t in M}
    half = sorted(gap, key=lambda t: (gap[t], t))[:len(gap) // 2]
    am = {t: M[t]["lp_cons"] - P[t]["lp_cons"] for t in both}
    q = np.quantile(list(am.values()), [1 / 3, 2 / 3])
    tercile = {t: int(v > q[0]) + int(v > q[1]) for t, v in am.items()}
    # Amendment 8: each model's surprise as a percentile among its own sites; > 0 = relatively more surprising to the author
    sm = rankdata([-M[t]["lp_cons"] for t in both]) / len(both)
    sp = rankdata([-P[t]["lp_cons"] for t in both]) / len(both)
    rel = dict(zip(both, sm - sp))
    qr = np.quantile(sm - sp, [1 / 3, 2 / 3])
    within = {t: int(v > qr[0]) + int(v > qr[1]) for t, v in rel.items()}
    lm, lp = [M[t]["lp_cons"] for t in both], [P[t]["lp_cons"] for t in both]
    track = {"logp_split_vs_peer_lp": spearmanr([am[t] for t in both], lp)[0],
             "logp_split_vs_author_lp": spearmanr([am[t] for t in both], lm)[0],
             "within_split_vs_peer_surprise": spearmanr(sm - sp, [-x for x in lp])[0],
             "within_split_vs_author_surprise": spearmanr(sm - sp, [-x for x in lm])[0]}
    paired = [{"problem": M[t]["problem"], "d": am[t]} for t in both]
    out = {"author": summary(M, a.B), "peer": summary(P, a.B),
           "author_minus_peer_lp_cons_mean": boot(paired, lambda x: np.mean([r["d"] for r in x]), a.B, 2),
           "author_minus_peer_lp_cons_median": boot(paired, lambda x: np.median([r["d"] for r in x]), a.B, 3),
           "h2b_low_surprise_half": half, "h2_tercile_cuts": [round(float(x), 3) for x in q], "h2_tercile": tercile,
           "h2_tercile_within_cuts": [round(float(x), 3) for x in qr], "h2_tercile_within": within,
           "split_spearman": {k: round(float(v), 3) for k, v in track.items()}}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("h2b_low_surprise_half", "h2_tercile", "h2_tercile_within")}, indent=1))


if __name__ == "__main__":
    main()
