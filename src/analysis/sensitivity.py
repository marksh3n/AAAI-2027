# two sensitivity checks cited in the paper: ICC(1) on the 262 level 4-5 problems all three models share, and the
# within-problem AUROC of the new-problem probe with every problem weighted equally (the checks use pair weighting).
#   python src/analysis/sensitivity.py --fresh data/fresh --out results/sensitivity.json
import argparse, json
import numpy as np
import pandas as pd

import consistency as C
import fresh as F
import inputs as I
from inputs import S


def shared_icc(n_boot=2000, seed=0):
    l45 = {str(json.loads(x)["problem_id"]) for x in open(I.MINISTRAL_PROBLEMS)}
    out = {}
    for m in ("deepseek", "qwen3", "ministral"):
        df = C.model_sources(m)
        pp = C.per_problem(df[df.problem_id.astype(str).isin(l45)])
        pt = C.stats(np.ones((1, len(pp))), pp)["icc"][0]
        b = C.stats(S.problem_draws(len(pp), n_boot, seed), pp)["icc"]
        out[m] = {"icc": float(pt), "lo": float(np.nanpercentile(b, 2.5)), "hi": float(np.nanpercentile(b, 97.5)),
                  "problems": len(pp)}
    return out


def fresh_macro(d, n_boot=2000, seed=0):
    tr = F.load_sources(f"{d}/sources.jsonl")
    f = pd.read_parquet(f"{d}/feats/feats.parquet")
    f = f[(f.checkpoint == F.CUT) & f.trace_id.isin(tr.index)].reset_index(drop=True)
    X = np.asarray(np.load(f"{d}/feats/acts_L20.npy", mmap_mode="r")[f.row.values], np.float32)
    y = (~(tr.loc[f.trace_id, "is_correct"] & ~tr.loc[f.trace_id, "trunc"])).astype(int).values
    g = f.problem_id.astype(str).values
    sc = F.probe_y(X, y, g)
    P = S.Pairs(y, g)
    r = P.wins(sc) / P.pairs
    W = S.problem_draws(len(P.pids), n_boot, seed)
    m = (W @ r) / W.sum(1)
    return {"pair_weighted": float(P.auroc(sc)["weighted"]), "problem_weighted": float(r.mean()),
            "lo": float(np.nanpercentile(m, 2.5)), "hi": float(np.nanpercentile(m, 97.5)), "problems": len(P.pids)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"icc_shared_levels_4_5": shared_icc(), "fresh_within_auroc": fresh_macro(a.fresh)}
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
