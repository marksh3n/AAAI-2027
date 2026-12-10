# SciBench transfer analysis. Inputs (graded with grade.py): <dir>/qwen3/{sources.jsonl,bank.jsonl,feats/}
# (the "qwen3" folder name only reuses inputs.py's layer-20 non-DeepSeek loader; the model is DeepSeek).
# Runs the repo's fresh.py pieces (probe discrimination, restart envelope, consistency) and replicate.py's D/capture.
#   E0_DATA=<dir> python analyze.py <dir> <problems.jsonl> <out>
import json, os, sys, subprocess
import numpy as np, pandas as pd
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path[:0] = [f"{REPO}/src/analysis", f"{REPO}/src/probe_cmp"]
import stats as S
import allocation as AL
import fresh as F
from determination import probe_y

d, probs_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
probs = {json.loads(l)["problem_id"]: json.loads(l) for l in open(probs_path)}
tr = F.load_sources(f"{d}/qwen3/sources.jsonl")
res = {"problems": int(tr.problem_id.nunique()), "traces": len(tr)}
f = pd.read_parquet(f"{d}/qwen3/feats/feats.parquet")
f = f[(f.checkpoint == F.CUT) & f.trace_id.isin(tr.index)].reset_index(drop=True)
X = np.asarray(np.load(f"{d}/qwen3/feats/acts_L20.npy", mmap_mode="r")[f.row.values], np.float32)
y = (~(tr.loc[f.trace_id, "is_correct"] & ~tr.loc[f.trace_id, "trunc"])).astype(int).values
g = f.problem_id.astype(str).values
sc = pd.Series(probe_y(X, y, g), index=f.trace_id.values)
para = pd.Series(np.log1p(f.prefix_text.str.count("\n\n").values), index=f.trace_id.values)
# label-free difficulty: failure rate of the OTHER problems from the same textbook
ok = (tr.is_correct & ~tr.trunc)
pf = (1 - ok.groupby(tr.problem_id).mean())
book = {p: probs[p]["subject"] for p in pf.index}
bk = pd.DataFrame({"fail": pf, "book": pd.Series(book)})
sums, cnts = bk.groupby("book").fail.sum(), bk.groupby("book").fail.size()
loo = {p: (sums[b] - bk.fail[p]) / (cnts[b] - 1) for p, b in book.items()}
diff = pd.Series([loo[str(p)] for p in g], index=f.trace_id.values)
res["discrimination"] = {"probe": F.discrimination(sc, tr), "paragraphs": F.discrimination(para, tr),
                         "textbook_difficulty": F.discrimination(diff, tr)}
flags = {q: (sc > sc.quantile(1 - q)).to_dict() for q in AL.QS}
per = AL.evaluate(AL.pools(tr), flags)
table, info = F.envelope(per, tr)
table.to_csv(f"{out}/equal_compute.csv", index=False)
res["restart_info"], res["restarts"] = info, table.to_dict("records")
import consistency as C
df = pd.DataFrame({"problem_id": tr.problem_id, "is_correct": tr.is_correct, "n_gen": tr.n_gen, "truncated": tr.trunc})
df["ok"] = df.is_correct & ~df.truncated
pp = C.per_problem(df)
point = {k: float(v[0]) for k, v in C.stats(np.ones((1, len(pp))), pp).items()}
boot = C.stats(S.problem_draws(len(pp), 2000, 0), pp)
res["consistency"] = {k: {"value": point[k], "lo": float(np.nanpercentile(boot[k], 2.5)),
                          "hi": float(np.nanpercentile(boot[k], 97.5))} for k in point}
res["accuracy_by_book"] = {b: float(1 - bk[bk.book == b].fail.mean()) for b in sorted(set(book.values()))}
res["share_live_4096"] = float((tr.n_gen > F.CUT).mean())
json.dump(res, open(f"{out}/summary.json", "w"), indent=1, default=float)
print(json.dumps({k: res[k] for k in ("problems", "traces", "share_live_4096")}))
for k, v in res["discrimination"].items():
    print(k, {kk: (np.round(vv, 3).tolist() if not isinstance(vv, int) else vv) for kk, vv in v.items()})
print(table.round(3).to_string(index=False))
print({k: round(v["value"], 3) for k, v in res["consistency"].items()})
# D and capture with the paper's replicate.py, unchanged
if os.path.exists(f"{d}/qwen3/bank.jsonl"):
    env = dict(os.environ, E0_DATA=d)
    subprocess.run([sys.executable, f"{REPO}/src/analysis/replicate.py", "--model", "qwen3", "--out", f"{out}/replicate"],
                   env=env, check=True)
