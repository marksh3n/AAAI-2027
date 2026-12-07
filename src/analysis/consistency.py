# run-to-run consistency of the source traces on every problem (no re-runs, no states): how often attempts at
# the same problem agree, how much of the outcome variance lies between problems (ICC), where the wrong attempts
# sit (mixed problems, the re-run cohort, traces that never finish), and what a timeout at T tokens flags.
# a source that hits the 32,768-token limit counts as wrong, as in the paper's accuracies. every interval is a
# problem bootstrap (stats.problem_draws), so all quantities of a model share the same draws.
#   python src/analysis/consistency.py --out results/consistency          # every model whose sources exist
import argparse, json, os
import numpy as np
import pandas as pd

import inputs as I
from inputs import S

CUT = I.CUT
TIMEOUTS = (4096, 8192, 16384)


def model_sources(model):
    if model == "deepseek":
        tr = I.ds_sources()
        df = pd.DataFrame({"problem_id": tr.problem_id, "is_correct": tr.is_correct.astype(bool),
                           "n_gen": tr.n_gen, "truncated": tr.truncated})
    else:
        df = I.sources(f"{I.DATA}/{model}/sources.jsonl")
    df["ok"] = df.is_correct & ~df.truncated  # limit-hit counts as wrong
    return df


def cohort_mask(df, cut=CUT):
    # the re-run cohort at cut, recomputed from sources alone: finished sources past the cut, in problems where
    # these include a correct and a wrong source, at least two per problem (gpu_prep.cohort + inputs.both_outcomes)
    pool = (df.n_gen > cut) & ~df.truncated
    g = df[pool].groupby("problem_id").ok
    good = (g.size() >= 2) & (g.nunique() == 2)
    return pool & df.problem_id.map(good).fillna(False).astype(bool)


def per_problem(df):
    # every quantity below is a ratio of sums over problems, so one row per problem is enough to bootstrap
    df = df.assign(wrong=~df.ok, silent=~df.ok & ~df.truncated, coh=cohort_mask(df))
    df["coh_wrong"] = df.coh & df.wrong
    all_ok = df.groupby("problem_id").ok.transform("all")
    cols = {"n": ("ok", "size"), "k": ("ok", "sum"), "wrong": ("wrong", "sum"), "limit": ("truncated", "sum"),
            "silent": ("silent", "sum"), "coh": ("coh", "sum"), "coh_wrong": ("coh_wrong", "sum")}
    for t in TIMEOUTS:
        df[f"f{t}"] = df.n_gen > t
        df[f"fw{t}"] = df[f"f{t}"] & df.wrong
        df[f"fl{t}"] = df[f"f{t}"] & df.truncated
        df[f"fa{t}"] = df[f"f{t}"] & all_ok
        cols |= {f"f{t}": (f"f{t}", "sum"), f"fw{t}": (f"fw{t}", "sum"), f"fl{t}": (f"fl{t}", "sum"),
                 f"fa{t}": (f"fa{t}", "sum")}
    pp = df.groupby("problem_id").agg(**cols).astype(float)
    k, n = pp.k, pp.n
    pp["mixed"] = ((k > 0) & (k < n)).astype(float)
    pp["mixed_wrong"] = pp.mixed * pp.wrong
    pp["allwrong_wrong"] = (k == 0) * pp.wrong
    pp["cohort_problem"] = (pp.coh > 0).astype(float)
    pp["disagree"] = np.where(n > 1, 2 * k * (n - k) / (n * np.maximum(n - 1, 1)), 0)  # two attempts disagree
    pp["k2_n"] = k ** 2 / n
    pp["ssw"] = k * (1 - k / n)
    pp["n2"] = n ** 2
    pp["one"] = 1.0
    return pp


def stats(W, pp):
    # W: (B, P) problem multiplicities (one row = the point estimate). returns a dict of (B,) arrays
    s = {c: W @ pp[c].values for c in pp.columns}
    P, N, K = s["one"], s["n"], s["k"]
    # one-way ANOVA ICC(1) for binary outcomes, unequal group sizes via n0
    ssb = s["k2_n"] - K ** 2 / N
    msb, msw = ssb / (P - 1), s["ssw"] / (N - P)
    n0 = (N - s["n2"] / N) / (P - 1)
    out = {"accuracy": K / N, "share_mixed": s["mixed"] / P, "pair_disagreement": s["disagree"] / P,
           "icc": (msb - msw) / (msb + (n0 - 1) * msw),
           "share_wrong_in_mixed": s["mixed_wrong"] / s["wrong"],
           "share_wrong_in_all_wrong_problems": s["allwrong_wrong"] / s["wrong"],
           "share_wrong_limit_hit": s["limit"] / s["wrong"],
           "share_wrong_in_cohort": s["coh_wrong"] / s["wrong"],
           "share_silent_wrong_in_cohort": s["coh_wrong"] / np.maximum(s["silent"], 1e-12),
           "share_problems_in_cohort": s["cohort_problem"] / P}
    for t in TIMEOUTS:
        f = np.maximum(s[f"f{t}"], 1e-12)
        out |= {f"timeout{t}_flagged": s[f"f{t}"] / N, f"timeout{t}_wrong_if_flagged": s[f"fw{t}"] / f,
                f"timeout{t}_wrong_if_not": (s["wrong"] - s[f"fw{t}"]) / np.maximum(N - s[f"f{t}"], 1e-12),
                f"timeout{t}_limit_hit_if_flagged": s[f"fl{t}"] / f,
                f"timeout{t}_flagged_in_all_correct_problems": s[f"fa{t}"] / f}
    return out


def run(model, n_boot=2000, seed=0):
    df = model_sources(model)
    pp = per_problem(df)
    point = {k: float(v[0]) for k, v in stats(np.ones((1, len(pp))), pp).items()}
    boot = stats(S.problem_draws(len(pp), n_boot, seed), pp)
    res = {k: {"value": point[k], "lo": float(np.nanpercentile(boot[k], 2.5)),
               "hi": float(np.nanpercentile(boot[k], 97.5))} for k in point}
    k, n = pp.k, pp.n
    n_mode = int(n.mode().iloc[0])
    bins = ({"0": k == 0, "1-2": (k >= 1) & (k <= 2), "3": k == 3, "4-5": (k >= 4) & (k <= 5), "6": k == 6}
            if n_mode == 6 and (n == 6).all() else {str(j): k == j for j in range(n_mode + 1)})
    res["distribution"] = {b: {"problems": int(m.sum()), "share": float(m.mean()), "wrong_attempts": int(pp.wrong[m].sum())}
                           for b, m in bins.items()}
    res["counts"] = {"problems": len(pp), "attempts": int(n.sum()), "wrong": int(pp.wrong.sum()),
                     "limit_hit": int(pp.limit.sum()), "silent_wrong": int(pp.silent.sum()),
                     "cohort_problems": int(pp.cohort_problem.sum()), "cohort_traces": int(pp.coh.sum()),
                     "cohort_wrong": int(pp.coh_wrong.sum()), "attempts_per_problem": {int(a): int(b) for a, b in n.value_counts().items()}}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(I.LABELS))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for m in a.models:
        src = I.DS_TRACES if m == "deepseek" else f"{I.DATA}/{m}/sources.jsonl"
        if not os.path.exists(src):
            print(f"{m}: {src} missing, skipped")
            continue
        res[m] = run(m, a.n_boot)
    json.dump(res, open(f"{a.out}/consistency.json", "w"), indent=1)
    for m, r in res.items():
        print(f"\n== {I.LABELS[m]}  {r['counts']}")
        for k, v in r.items():
            if isinstance(v, dict) and "value" in v:
                print(f"  {k:46s} {v['value']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")
        print("  distribution of correct attempts per problem:")
        for b, v in r["distribution"].items():
            print(f"    {b:>4s}: {v['problems']:4d} problems ({v['share']:.1%}), {v['wrong_attempts']} wrong attempts")


if __name__ == "__main__":
    main()
