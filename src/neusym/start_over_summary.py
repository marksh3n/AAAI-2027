# the start-over table across models, benchmarks and cuts: S6 (branch - fresh voting at equal tokens), the free
# 3-re-run prize, and two checks per set: re-run vs source accuracy of the same traces (a gap means the restart pool
# or the budget differs from the re-runs) and the source accuracy of traces still running at the cut vs the rest
#   python src/neusym/start_over_summary.py --set name=sources:bank:cut [...] --e2 e1_sources:e2:e2_out --out summary.json
import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import load_bank, load_reach, sources  # noqa: E402


def bank_traces(bank, cut):
    has = set()
    for line in open(bank):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("cut_token_idx") == cut and r.get("trace_id"):
            has.add((str(r["problem_id"]), int(r["trace_id"].rsplit("_", 1)[1])))
    return has


def checks(probs, src, has=None, B=2000, seed=0):
    # gap: re-run accuracy minus the source accuracy of the same traces; with a source pool that chose the problems
    # (mixed outcomes) it shows that pool's bias, which an independent pool (E1, or t0 re-runs) avoids
    rows = [x for v in probs.values() for x in v]
    q = np.array([p for p, v in probs.items() for _ in v])
    d = np.array([np.mean([c[1] for c in x[3]]) - x[4] for x in rows])
    u = np.unique(q)
    at = {p: np.flatnonzero(q == p) for p in u}
    rng = np.random.default_rng(seed)
    bs = [d[np.concatenate([at[p] for p in rng.choice(u, len(u))])].mean() for _ in range(B)]
    tr = sources(src)
    has = {(p, i) for p, i in (has or {(p, x[1]) for p, v in probs.items() for x in v}) if p in probs}
    alive = [ok for p in probs for i, (_, ok, _) in enumerate(tr[p]) if (p, i) in has]
    done = [ok for p in probs for i, (_, ok, _) in enumerate(tr[p]) if (p, i) not in has]
    return {"rerun_acc": float(np.mean([np.mean([c[1] for c in x[3]]) for x in rows])),
            "source_acc_same_traces": float(np.mean([x[4] for x in rows])),
            "gap": float(d.mean()), "gap_ci95": list(map(float, np.percentile(bs, [2.5, 97.5]))),
            "independent_pool": bool(rows[0][1] == -1 or src.endswith("e1_sources.jsonl")),
            "source_acc_with_prefix": float(np.mean(alive)), "n_with_prefix": len(alive),
            "source_acc_without_prefix": float(np.mean(done)) if done else None, "n_without_prefix": len(done)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", required=True, help="name=sources:bank:cut; results read from --dir")
    ap.add_argument("--e2", help="e1_sources:e2_prefixes:e2_out for the E2 row (results in results/neusym/b4)")
    ap.add_argument("--dir", default="results/neusym/start_over")
    ap.add_argument("--b4", default="results/neusym/b4")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    specs = [(n, *v.split(":")) for n, v in (s.split("=", 1) for s in a.set)]
    if a.e2:
        e1, e2, e2o = a.e2.split(":")
        probs = load_reach(e1, e2, e2o)
        s6, pr = json.load(open(f"{a.b4}/s6.json")), json.load(open(f"{a.b4}/reach_cost.json"))
        out["e2"] = {"s6": s6, "prize_j3_free": pr["j3_free"], "checks": checks(probs, e1)}
    for n, src, bank, cut in specs:
        probs = load_bank(src, bank, int(cut), 6)
        out[n] = {"s6": json.load(open(f"{a.dir}/s6_{n}.json")),
                  "prize_j3_free": json.load(open(f"{a.dir}/prize_{n}.json"))["j3_free"],
                  "checks": checks(probs, src, bank_traces(bank, int(cut)))}
    json.dump(out, open(a.out, "w"), indent=1)
    for n, r in out.items():
        s, p, c = r["s6"], r["prize_j3_free"], r["checks"]
        print(f"{n:20s} S6 {100 * s['diff']:+.1f} [{100 * s['ci95'][0]:+.1f}, {100 * s['ci95'][1]:+.1f}] n={s['n']}  "
              f"prize {100 * p['minus_fresh_vote']:+.1f}  gap {100 * c['gap']:+.1f}  independent pool {c['independent_pool']}  "
              f"alive {c['source_acc_with_prefix']:.2f} vs done {c['source_acc_without_prefix'] if c['source_acc_without_prefix'] is None else round(c['source_acc_without_prefix'], 2)}")


if __name__ == "__main__":
    main()
