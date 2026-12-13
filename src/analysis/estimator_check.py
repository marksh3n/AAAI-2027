# D on the DAI cohorts under the pooled denominator and under determination.total_sums. appendix only.
#   python src/analysis/estimator_check.py --out results/x0/old_new.csv
import argparse, json, os
import numpy as np
import pandas as pd

import inputs as I
from inputs import DT, S


def pooled_total(t):
    ok = np.stack(t.ok.values).astype(float)
    out = {}
    for p, idx in t.groupby("problem_id").indices.items():
        v, n = ok[idx].ravel(), ok[idx].size
        out[p] = (len(idx) - 1) * v.mean() * (1 - v.mean()) * n / (n - 1)
    return pd.Series(out)


def d(t, total):
    t = t[t.groupby("problem_id").trace_id.transform("size") >= 2].reset_index(drop=True)
    A, B, _ = DT.halves(t)
    fix = DT.sums(t.problem_id.values, A, B)
    pids = fix.index.values
    f, tot = fix.loc[pids].values, total(t).loc[pids].values
    dr = S.problem_draws(len(pids), 2000, 0)
    lo, hi = S.ci((dr @ f) / (dr @ tot))
    return f.sum() / tot.sum(), lo, hi, len(pids), len(t), t.groupby("problem_id").size().mean()


ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
split = json.load(open(os.path.join(I.ROOT, "results", "split.json")))
halves = {"explore": set(map(str, split["explore"])), "holdout": set(map(str, split["holdout"]))}
cells = [("deepseek", "drop", (512, 2048, 4096)), ("qwen3", "drop", (4096,)),
         ("ministral", "drop", (4096,)), ("ministral", "wrong", (4096,))]
rows = []
for model, rule, cuts in cells:
    if model != "deepseek" and not os.path.exists(f"{I.DATA}/{model}/bank.jsonl"):
        print(f"{model}: no bank.jsonl under {I.DATA}, skipped")
        continue
    tr, t = I.bank(model, rule, cuts=cuts)
    K = np.stack(t.ok.values).shape[1]
    for cut in cuts:
        tc = I.both_outcomes(t[t.cut == cut].reset_index(drop=True), tr)
        subsets = [("all", tc)] + ([(h, tc[tc.problem_id.isin(p)]) for h, p in halves.items()] if model == "deepseek" else [])
        for name, s in subsets:
            o, n = d(s, pooled_total), d(s, DT.total_sums)
            rows.append({"model": model, "limit_hits": rule, "cut": cut, "subset": name, "K": K,
                         "D_pooled": o[0], "D_pooled_lo": o[1], "D_pooled_hi": o[2],
                         "D": n[0], "D_lo": n[1], "D_hi": n[2], "problems": n[3], "cuts": n[4], "mean_m": n[5]})
            print(f"{model} {rule} {cut} {name}: pooled {o[0]:.4f} -> corrected {n[0]:.4f} [{n[1]:.4f}, {n[2]:.4f}], "
                  f"{n[3]} problems, {n[4]} cuts")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
pd.DataFrame(rows).round(4).to_csv(a.out, index=False)
