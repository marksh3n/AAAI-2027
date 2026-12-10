# Post hoc: "still running at T tokens" as a free monitor on SciBench, within problem, all source traces,
# computed as for MATH (wrong = not correct or limit-hit).
#   python running_at_T.py <graded sources.jsonl> <out.json>
import json, os, sys, numpy as np, pandas as pd
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path[:0] = [f"{REPO}/src/analysis", f"{REPO}/src/probe_cmp"]
import stats as S

def disc(y, s, g, n_boot=2000, seed=0):  # same as the MATH computation of this monitor
    pairs = S.Pairs(y, g); pids = np.unique(g)
    draws = S.problem_draws(len(pids), n_boot, seed)
    out = {"n": len(y), "problems": len(pids), "pooled": S.pooled_auroc(y, s), "pooled_ci": S.ci(S.boot_pooled(y, s, g, pids, draws))}
    idx = np.searchsorted(pids, pairs.pids)
    out.update(within=pairs.auroc(s)["weighted"], within_ci=S.ci(S.boot_within(pairs, s, draws[:, idx])[0]),
               pairs=int(pairs.pairs.sum()))
    return out
rows = [{"problem_id": str(r["problem_id"]), "wrong": int(not (s["correct"] and not s["truncated"])), "n_gen": s["n_gen"]}
        for r in map(json.loads, open(sys.argv[1])) for s in r["samples"]]
d = pd.DataFrame(rows)
ga = d.problem_id.values
res = {f"running_at_{T}_all": disc(d.wrong.values, (d.n_gen > T).astype(float).values, ga) for T in (4096, 8192)}
json.dump(res, open(sys.argv[2], "w"), indent=1, default=float); print(json.dumps(res, default=float))
