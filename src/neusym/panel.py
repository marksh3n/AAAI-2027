# H2 generalization panel (amendment 1): delta_M - delta_Q for every (dataset, continuer Q) cell, and pooled
# gaps, with one problem-cluster bootstrap per dataset shared by all of its cells (cells that share the author's
# continuations are correlated; a meta-analysis of separate intervals would ignore that).
#   pooled: mean over all cells; per continuer (mean over datasets); per dataset (mean over continuers)
#   reading: "pooled excess, no contradicting cell" if the all-cell lower bound > 0, no cell upper bound < 0, >= 3/4 of points > 0
#   admission (amendment 1), checked here when the inputs are given: continuer smoke (--smoke DATASET CONTINUER FILE)
#   >= 90% samples finished or parseable and clean success in [0.15, 0.95]; dataset (--source DATASET FILE, DeepSeek's
#   source run) accuracy in [0.25, 0.95] and median trace <= 12,000 tokens; >= 100 sites from >= 60 problems.
#   A failed cell is reported with its gate and left out of the pools. Amendment 6: a cell with < 30 informative sites
#   (continuer's clean success > 0) cannot count as non-contradicting, and the reading also needs the pooled phi gap.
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


N_INFORMATIVE = 30


def samples(path):
    return [x for r in map(json.loads, open(path)) for x in r["samples"]]


def gate_continuer(path):
    xs = samples(path)
    clean = [bool(x["correct"]) for r in map(json.loads, open(path)) if r["prefix_id"].endswith("/clean")
             for x in r["samples"]]
    fin = np.mean([not x.get("truncated", False) or x.get("answer") is not None for x in xs])
    rate = np.mean(clean) if clean else np.nan
    fails = ([f"finished or parseable {fin:.2f} < 0.90"] if fin < 0.9 else []) + \
        ([f"clean success {rate:.2f} outside [0.15, 0.95]"] if not 0.15 <= rate <= 0.95 else [])
    return {"finished_or_parseable": float(fin), "clean_success": float(rate), "fails": fails}


def gate_dataset(path, d):
    xs = samples(path) if path else []
    out, fails = {"n_sites": int(len(d["prob"])), "n_problems": int(len(np.unique(d["prob"])))}, []
    if xs:
        out["source_accuracy"] = float(np.mean([bool(x["correct"]) for x in xs]))
        out["median_trace"] = float(np.median([x.get("n_gen", x.get("n", 0)) for x in xs]))
        if not 0.25 <= out["source_accuracy"] <= 0.95:
            fails.append(f"source accuracy {out['source_accuracy']:.2f} outside [0.25, 0.95]")
        if out["median_trace"] > 12000:
            fails.append(f"median trace {out['median_trace']:.0f} > 12,000")
    if out["n_sites"] < 100 or out["n_problems"] < 60:
        fails.append(f"{out['n_sites']} sites from {out['n_problems']} problems (< 100 from 60)")
    out["fails"] = fails
    return out


def gaps(data, idx):
    g = {}
    for ds, d in data.items():
        i = idx[ds]
        dm = H.fit(d["A"][i, 0], d["A"][i, 1], d["kA"])["delta"]
        pm = H.phi(d["A"][i, 0], d["A"][i, 1])
        for q, Q in d["Q"].items():
            g[ds, q] = dm - H.fit(Q[i, 0], Q[i, 1], d["kQ"][q])["delta"]
            g["phi", ds, q] = pm - H.phi(Q[i, 0], Q[i, 1])
    return g


def summary(g):
    phi = {c[1:]: v for c, v in g.items() if c[0] == "phi"}
    g = {c: v for c, v in g.items() if c[0] != "phi"}
    s = {"phi_all": np.mean(list(phi.values()))} if phi else {}
    cells = sorted(g)
    s["all"] = np.mean([g[c] for c in cells])
    for q in sorted({c[1] for c in cells}):
        s[f"continuer:{q}"] = np.mean([g[c] for c in cells if c[1] == q])
    for ds in sorted({c[0] for c in cells}):
        s[f"dataset:{ds}"] = np.mean([g[c] for c in cells if c[0] == ds])
    return s


def run(data, B=2000, seed=0):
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
    cells = {f"{c[0]}|{c[1]}": {"gap": float(v), "ci95": ci(bc[c]), "phi_gap": float(est[("phi",) + c]),
                                "n_sites": int(len(data[c[0]]["prob"])),
                                "n_problems": int(len(np.unique(data[c[0]]["prob"]))),
                                "n_informative": int((data[c[0]]["Q"][c[1]][:, 0] > 0).sum())}
             for c, v in est.items() if c[0] != "phi"}
    pooled = {k: {"gap": float(v), "ci95": ci(bs[k])} for k, v in summary(est).items()}
    pts = [c["gap"] for c in cells.values()]
    informative = [c for c in cells.values() if c["n_informative"] >= N_INFORMATIVE]
    general = pooled["all"]["ci95"][0] > 0 and pooled["phi_all"]["ci95"][0] > 0 \
        and all(c["ci95"][1] >= 0 for c in cells.values()) \
        and len(informative) >= 0.75 * len(cells) and np.mean(np.array(pts) > 0) >= 0.75
    return {"cells": cells, "pooled": pooled, "share_cells_positive": float(np.mean(np.array(pts) > 0)),
            "reading": "pooled excess, no contradicting cell" if general else "not shown", "B": B}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", nargs=6, action="append", required=True,
                    metavar=("DATASET", "CONTINUER", "SITES", "AUTHOR_OUT", "PEER_OUT", "PEER_TAG"))
    ap.add_argument("--smoke", nargs=3, action="append", default=[], metavar=("DATASET", "CONTINUER", "SMOKE_OUT"))
    ap.add_argument("--source", nargs=2, action="append", default=[], metavar=("DATASET", "DEEPSEEK_SOURCE_OUT"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = load(a.cell)
    src = dict(a.source)
    gates = {f"dataset:{ds}": gate_dataset(src.get(ds), d) for ds, d in data.items()}
    gates.update({f"{ds}|{q}": gate_continuer(path) for ds, q, path in a.smoke})
    for ds in list(data):
        if gates[f"dataset:{ds}"]["fails"]:
            data.pop(ds)
            continue
        for q in list(data[ds]["Q"]):
            if gates.get(f"{ds}|{q}", {"fails": []})["fails"]:
                data[ds]["Q"].pop(q)
        if not data[ds]["Q"]:
            data.pop(ds)
    res = run(data, a.boot) if data else {"cells": {}, "pooled": {}, "reading": "no admitted cell"}
    res["gates"] = gates
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res["pooled"].items():
        print(f"{k:22s} {v['gap']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    print(res["reading"])


if __name__ == "__main__":
    main()
