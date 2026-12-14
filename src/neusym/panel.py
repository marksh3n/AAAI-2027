# H2 generalization panel (amendment 1): delta_M - delta_Q for every (dataset, continuer Q) cell, and pooled
# gaps, with one problem-cluster bootstrap per dataset shared by all of its cells (cells that share the author's
# continuations are correlated; a meta-analysis of separate intervals would ignore that).
#   pooled: mean over all cells; per continuer (mean over datasets); per dataset (mean over continuers)
#   reading: "pooled excess, no contradicting cell" if the all-cell lower bound > 0, no cell upper bound < 0, >= 3/4 of points > 0
#   python src/neusym/panel.py --cell math qwen3 sites.jsonl author_out.jsonl peer_out.jsonl peer/ [--cell ...] --out panel.json
import argparse, json, os, sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import h2 as H2  # noqa: E402
import harm as H  # noqa: E402


def load(cells):
    # per dataset: problems, author (clean, cons) per site, and per continuer (clean, cons) on the same sites
    data = defaultdict(lambda: {"sites": None, "A": None, "Q": {}, "kQ": {}})
    for ds, q, sites, a_out, q_out, tag in cells:
        s = list(map(json.loads, open(sites)))
        (A, kA), (Qs, kQ) = H2.successes(a_out), H2.successes(q_out, tag)
        d = data[ds]
        if d["sites"] is None:
            d["sites"], d["A"], d["kA"] = s, A, kA
        d["Q"][q] = Qs
        d.setdefault("kQ", {})[q] = kQ
    out = {}
    for ds, d in data.items():
        keep = [s for s in d["sites"] if all((s["trace_id"], v) in d["A"] for v in ("clean", "consequential"))
                and all((s["trace_id"], v) in Q for Q in d["Q"].values() for v in ("clean", "consequential"))]
        t = [s["trace_id"] for s in keep]
        out[ds] = {"prob": np.array([int(s["problem_id"]) for s in keep]), "kA": d["kA"], "kQ": d["kQ"],
                   "A": np.array([[d["A"][x, "clean"], d["A"][x, "consequential"]] for x in t], float),
                   "Q": {q: np.array([[Q[x, "clean"], Q[x, "consequential"]] for x in t], float) for q, Q in d["Q"].items()}}
    return out


def gaps(data, idx):
    g = {}
    for ds, d in data.items():
        i = idx[ds]
        dm = H.fit(d["A"][i, 0], d["A"][i, 1], d["kA"])["delta"]
        for q, Q in d["Q"].items():
            g[ds, q] = dm - H.fit(Q[i, 0], Q[i, 1], d["kQ"][q])["delta"]
    return g


def summary(g):
    cells = sorted(g)
    s = {"all": np.mean([g[c] for c in cells])}
    for q in sorted({c[1] for c in cells}):
        s[f"continuer:{q}"] = np.mean([g[c] for c in cells if c[1] == q])
    for ds in sorted({c[0] for c in cells}):
        s[f"dataset:{ds}"] = np.mean([g[c] for c in cells if c[0] == ds])
    return s


def run(data, B=1000, seed=0):
    full = {ds: np.arange(len(d["prob"])) for ds, d in data.items()}
    est = gaps(data, full)
    rows = {ds: {p: np.flatnonzero(d["prob"] == p) for p in np.unique(d["prob"])} for ds, d in data.items()}
    rng = np.random.default_rng(seed)
    bc, bs = defaultdict(list), defaultdict(list)
    for _ in range(B):
        idx = {ds: np.concatenate([r[p] for p in rng.choice(list(r), len(r))]) for ds, r in rows.items()}
        g = gaps(data, idx)
        for c, v in g.items():
            bc[c].append(v)
        for k, v in summary(g).items():
            bs[k].append(v)
    ci = lambda x: list(map(float, np.percentile(x, [2.5, 97.5])))
    cells = {f"{ds}|{q}": {"gap": float(v), "ci95": ci(bc[ds, q]), "n_sites": int(len(data[ds]["prob"])),
                           "n_problems": int(len(np.unique(data[ds]["prob"])))} for (ds, q), v in est.items()}
    pooled = {k: {"gap": float(v), "ci95": ci(bs[k])} for k, v in summary(est).items()}
    pts = [c["gap"] for c in cells.values()]
    general = pooled["all"]["ci95"][0] > 0 and all(c["ci95"][1] >= 0 for c in cells.values()) \
        and np.mean(np.array(pts) > 0) >= 0.75
    return {"cells": cells, "pooled": pooled, "share_cells_positive": float(np.mean(np.array(pts) > 0)),
            "reading": "pooled excess, no contradicting cell" if general else "not shown", "B": B}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", nargs=6, action="append", required=True,
                    metavar=("DATASET", "CONTINUER", "SITES", "AUTHOR_OUT", "PEER_OUT", "PEER_TAG"))
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = run(load(a.cell), a.boot)
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res["pooled"].items():
        print(f"{k:22s} {v['gap']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    print(res["reading"])


if __name__ == "__main__":
    main()
