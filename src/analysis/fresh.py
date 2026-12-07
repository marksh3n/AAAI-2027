# the confirmation run on fresh problems (results/fresh/checks.md): DeepSeek sources on MATH test problems outside
# MATH-500, run once with every analysis below fixed before the run. same policies, orders and baseline as the
# equal-compute table (allocation.py, t5_envelope.py); probe = layer-20 state at 4,096, grouped out-of-fold on these
# traces; pooled vs within-problem AUROC of that probe; run-to-run consistency (consistency.py).
#   python src/analysis/fresh.py --sources <sources.jsonl> --feats <feats dir> --out results/fresh
import argparse, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "probe_cmp")]
import allocation as AL  # noqa: E402
import consistency as C  # noqa: E402
import stats as S  # noqa: E402
from determination import probe_y  # noqa: E402

N = 6
CUT = 4096
SHOW = ["maj@1", "probe(q0.25)", "random(q0.25)", "probe(q0.5)", "random(q0.5)", "restart(T4096,R1)",
        "restart(T8192,R1)", "restart(T8192,R2)", "restart(T8192,R5)", "short-1@2", "oracle", "random(q_oracle)"]


def load_sources(path):
    rows = []
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # a torn last line
        if r.get("round", 0) != 0:
            continue
        for s in r["samples"]:
            rows.append({"trace_id": f"{r['problem_id']}_{s['sample_idx']}", "problem_id": str(r["problem_id"]),
                         "is_correct": bool(s["correct"]), "n_gen": int(s["n_gen"]), "trunc": bool(s["truncated"]),
                         "answer": s.get("answer")})
    tr = pd.DataFrame(rows).drop_duplicates("trace_id").set_index("trace_id", drop=False)
    full = tr.groupby("problem_id").size()
    return tr[tr.problem_id.isin(full.index[full == N])]  # a problem counts once all its sources finished


def envelope(per, tr, n_boot=2000, seed=0):
    # t5_envelope.py on one problem set: every policy against the upper envelope of maj@k and short-1@k at its tokens
    wrong = ~(tr.is_correct & ~tr.trunc)
    live = tr.n_gen > CUT
    q = (wrong & live).sum() / live.sum()
    o = AL.evaluate(AL.pools(tr), {"oracle": (wrong & live).to_dict()})
    o = o[o.policy == "probe(qoracle)"].assign(policy="oracle")
    b, r = (per[per.policy == p].set_index("problem_id") for p in ("maj@1", "restart(T4096,R1)"))
    rq = ((1 - q) * b[["acc", "tokens"]] + q * r[["acc", "tokens"]]).reset_index().assign(policy="random(q_oracle)")
    per = pd.concat([per, o, rq], ignore_index=True)
    pids = np.sort(per.problem_id.unique())
    A = per.pivot(index="problem_id", columns="policy", values="acc").loc[pids]
    T = per.pivot(index="problem_id", columns="policy", values="tokens").loc[pids]
    w = np.vstack([np.ones(len(pids)), S.problem_draws(len(pids), n_boot, seed)])
    Am, Tm = (w @ A.values) / w.sum(1, keepdims=True), (w @ T.values) / w.sum(1, keepdims=True)
    col = {c: i for i, c in enumerate(A.columns)}
    maj = [col[f"maj@{k}"] for k in range(1, 6)]
    sh = [col["maj@1"]] + [col[f"short-1@{k}"] for k in range(2, N + 1)]

    def env(bi, t):
        return np.nanmax([np.interp(t, Tm[bi, m], Am[bi, m], left=np.nan, right=np.nan) for m in (maj, sh)])

    rows = []
    for c in SHOW:
        d = np.array([Am[bi, col[c]] - env(bi, Tm[bi, col[c]]) for bi in range(len(w))])
        lo, hi = S.ci(d[1:])
        rows.append({"policy": c, "acc": Am[0, col[c]], "tokens": Tm[0, col[c]], "vs_envelope_pp": 100 * d[0],
                     "lo": 100 * lo, "hi": 100 * hi})
    for a, bname in (("probe(q0.25)", "random(q0.25)"), ("probe(q0.5)", "random(q0.5)"), ("oracle", "random(q_oracle)")):
        d = Am[:, col[a]] - Am[:, col[bname]]
        lo, hi = S.ci(d[1:])
        rows.append({"policy": f"{a} minus {bname}", "acc": np.nan, "tokens": Tm[0, col[a]] - Tm[0, col[bname]],
                     "vs_envelope_pp": 100 * d[0], "lo": 100 * lo, "hi": 100 * hi})
    return pd.DataFrame(rows), {"problems": len(pids), "live_traces": int(live.sum()), "live_wrong_share": float(q)}


def discrimination(sc, tr, n_boot=2000, seed=0):
    # pooled and within-problem AUROC of a score over the traces live at the cut, paired bootstrap of the gap
    y = (~(tr.loc[sc.index, "is_correct"] & ~tr.loc[sc.index, "trunc"])).astype(int).values
    g = tr.loc[sc.index, "problem_id"].values
    s = sc.values
    pairs = S.Pairs(y, g)
    pids = np.unique(g)
    draws = S.problem_draws(len(pids), n_boot, seed)
    pooled = S.boot_pooled(y, s, g, pids, draws)
    # within: draws over the problems that have pairs, mapped from the same draws
    idx = np.searchsorted(pids, pairs.pids)
    within = S.boot_within(pairs, s, draws[:, idx])[0]
    pt_pooled, pt_within = S.pooled_auroc(y, s), pairs.auroc(s)["weighted"]
    return {"pooled": pt_pooled, "pooled_ci": S.ci(pooled), "within": pt_within, "within_ci": S.ci(within),
            "gap": pt_pooled - pt_within, "gap_ci": S.ci(pooled - within), "traces": len(y),
            "problems": len(pids), "pair_problems": len(pairs.pids), "pairs": int(pairs.pairs.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", required=True)
    ap.add_argument("--feats", required=True, help="dir with feats.parquet and acts_L20.npy (gpu_prep extract)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr = load_sources(a.sources)
    f = pd.read_parquet(f"{a.feats}/feats.parquet")
    f = f[(f.checkpoint == CUT) & f.trace_id.isin(tr.index)].reset_index(drop=True)
    acts = np.load(f"{a.feats}/acts_L20.npy", mmap_mode="r")
    X = np.asarray(acts[f.row.values], np.float32)
    y = (~(tr.loc[f.trace_id, "is_correct"] & ~tr.loc[f.trace_id, "trunc"])).astype(int).values
    g = f.problem_id.astype(str).values
    sc = pd.Series(probe_y(X, y, g), index=f.trace_id.values)
    # paragraphs so far, the paper's length readout, as a reference
    para = pd.Series(np.log1p(f.prefix_text.str.count("\n\n").values), index=f.trace_id.values)
    flags = {q: (sc > sc.quantile(1 - q)).to_dict() for q in AL.QS}
    per = AL.evaluate(AL.pools(tr), flags)
    per.to_csv(f"{a.out}/per_problem.csv", index=False)
    table, info = envelope(per, tr)
    table.to_csv(f"{a.out}/equal_compute.csv", index=False)
    disc = {"probe": discrimination(sc, tr), "length": discrimination(para, tr)}
    df = pd.DataFrame({"problem_id": tr.problem_id, "is_correct": tr.is_correct, "n_gen": tr.n_gen,
                       "truncated": tr.trunc})
    df["ok"] = df.is_correct & ~df.truncated
    pp = C.per_problem(df)
    point = {k: float(v[0]) for k, v in C.stats(np.ones((1, len(pp))), pp).items()}
    boot = C.stats(S.problem_draws(len(pp), 2000, 0), pp)
    cons = {k: {"value": point[k], "lo": float(np.nanpercentile(boot[k], 2.5)), "hi": float(np.nanpercentile(boot[k], 97.5))}
            for k in point}
    cons["distribution"] = {str(j): int((pp.k == j).sum()) for j in range(N + 1)}
    json.dump({"info": info, "discrimination": disc, "consistency": cons}, open(f"{a.out}/summary.json", "w"),
              indent=1, default=float)
    print(f"{info}\n{table.round(3).to_string(index=False)}")
    for k, v in disc.items():
        print(f"{k}: pooled {v['pooled']:.3f} {np.round(v['pooled_ci'], 3)}, within {v['within']:.3f} "
              f"{np.round(v['within_ci'], 3)}, gap {v['gap']:.3f} {np.round(v['gap_ci'], 3)}")
    print({k: round(v["value"], 3) for k, v in cons.items() if isinstance(v, dict) and "value" in v})
    print(cons["distribution"])


if __name__ == "__main__":
    main()
