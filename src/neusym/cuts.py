# per-problem cuts c_p and problem lists from the fresh-600 selection sources (6 DeepSeek traces per problem).
#   c_p = frac x median selection-source length, rounded to 256, at least 512; frac 0.5, or 0.4 if fewer
#   than half of all selection sources are alive at their c_p. alive at c: n_gen > c and no </think> in ids[:c]
#   mixed: 1-5 of 6 sources correct. stratum: a seeded draw from the non-mixed problems, H2 site sources only
#   python src/neusym/cuts.py --sources data/fresh/sources.jsonl --out results/neusym
import argparse, hashlib, json, os, random
import numpy as np
import pandas as pd

THINK_END_ID = 151649
STEP, FLOOR = 256, 512
FRACS = (0.5, 0.4)
N_STRATUM, SEED = 200, 0


def load(path, think_end_id=THINK_END_ID):
    rows = []
    for line in open(path):
        r = json.loads(line)
        if r.get("round", 0) != 0:
            continue
        for s in r["samples"]:
            ids = s["token_ids"]
            rows.append({"problem_id": str(r["problem_id"]), "trace_id": f"{r['problem_id']}_{s['sample_idx']}",
                         "n_gen": s["n_gen"], "correct": bool(s["correct"]), "truncated": bool(s["truncated"]),
                         "think_end": ids.index(think_end_id) if think_end_id in ids else None})
    return pd.DataFrame(rows)


def cut_of(median, frac):
    return max(FLOOR, int(round(frac * median / STEP)) * STEP)


def alive(n_gen, think_end, c):
    return (n_gen > c) & (think_end.isna() | (think_end >= c))


def cuts(src, frac):
    c = src.groupby("problem_id").n_gen.median().map(lambda m: cut_of(m, frac))
    a = alive(src.n_gen, src.think_end.astype(float), src.problem_id.map(c))
    return c, a


def choose(src):
    for frac in FRACS:
        c, a = cuts(src, frac)
        if a.mean() >= 0.5:
            return frac, c, a
    return frac, c, a


def sha(ids):
    return hashlib.sha256("\n".join(sorted(ids, key=int)).encode()).hexdigest()


def lists(src):
    k = src.groupby("problem_id").correct.sum()
    mixed = sorted(k.index[(k > 0) & (k < 6)], key=int)
    rest = sorted(k.index[(k == 0) | (k == 6)], key=int)
    stratum = sorted(random.Random(SEED).sample(rest, N_STRATUM), key=int)
    return {"mixed": mixed, "stratum": stratum, "non_mixed": rest}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = load(a.sources)
    assert (src.groupby("problem_id").size() == 6).all()
    frac, c, al = choose(src)
    L = lists(src)
    src["alive"] = al.values
    per = src.groupby("problem_id").agg(sources=("trace_id", "size"), correct=("correct", "sum"),
                                        median_len=("n_gen", "median"), alive=("alive", "mean"))
    per["c_p"] = c
    per["list"] = ["mixed" if p in set(L["mixed"]) else "stratum" if p in set(L["stratum"]) else "-" for p in per.index]
    per = per.loc[sorted(per.index, key=int)]
    os.makedirs(a.out, exist_ok=True)
    per.to_csv(f"{a.out}/cuts.csv")
    sel = per[per.list != "-"]
    summary = {"sources": os.path.basename(a.sources), "frac": frac, "step": STEP, "floor": FLOOR,
               "alive_share_all": float(al.mean()), "alive_share_selected": float(src[src.problem_id.isin(sel.index)].alive.mean()),
               "c_p_quantiles": {q: float(np.quantile(sel.c_p, q)) for q in (0, .25, .5, .75, 1)},
               "lists": {k: {"n": len(v), "sha256": sha(v)} for k, v in L.items()},
               "stratum_draw": f"random.Random({SEED}).sample(non_mixed sorted by int id, {N_STRATUM})"}
    json.dump({**summary, "problems": {k: L[k] for k in ("mixed", "stratum")}}, open(f"{a.out}/problems.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
