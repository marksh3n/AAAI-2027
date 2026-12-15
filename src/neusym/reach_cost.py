# the re-run-guided restart with every token charged (the cut, the deciding re-runs, then the continuation or the
# fresh trace), against fresh traces with majority vote at the same mean cost; problem-cluster bootstrap.
#   python src/neusym/reach_cost.py --e1 <e1 sources> --e2 <e2 prefixes> --e2-out <e2 out> --out <json> [--j 3]
#   python src/neusym/reach_cost.py --e1 <sources> --bank <re-run bank> --cut 4096 --k 6 --out <json>
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import at_cost, load_bank, load_reach, restart_frontier  # noqa: E402


def prefix_policy(traces, t, cut, cont, source_ok, j, free=False, margin=0.0):
    # decide on j re-runs, score on the rest (all splits of the K re-runs), restart iff p_dec < r_D
    others = [x for i, x in enumerate(traces) if i != t]
    n = len(others)
    splits = [c for k in (n // 2, n - n // 2) for c in itertools.combinations(range(n), k)]
    rows = []
    for dec in itertools.combinations(range(len(cont)), j):
        A = [cont[i] for i in dec]
        Bh = [cont[i] for i in range(len(cont)) if i not in dec]
        pA, pB = np.mean([c[1] for c in A]), np.mean([c[1] for c in Bh])
        spent = cut + (0 if free else sum(c[2] for c in A))
        tok_cont = np.mean([c[2] for c in Bh])
        for D in splits:
            E = [others[i] for i in range(n) if i not in D]
            rD = np.mean([others[i][1] for i in D])
            rE, tok_new = np.mean([e[1] for e in E]), np.mean([e[2] for e in E])
            go = pA < rD - margin
            rows.append((rE if go else pB, spent + (tok_new if go else tok_cont), pB, cut + tok_cont, go))
    return np.mean(rows, 0)


def run(probs, j, B=2000, seed=0, free=False, per=None):
    # per: {problem: mean (acc, cost, continue acc, continue cost, restart rate)} from another rule (reach_reader.py)
    pids = sorted(probs)
    per = per or {q: np.mean([prefix_policy(*x, j, free) for x in probs[q]], 0) for q in pids}
    fr = {q: restart_frontier(probs[q][0][0]) for q in pids}

    def one(ids):
        m = np.mean([per[q] for q in ids], 0)
        acc, cost, acc_cont, cost_cont, rate = m
        ref, inside = at_cost([fr[q] for q in ids], cost)
        return {"acc": acc, "cost": cost, "fresh_vote_acc_at_cost": ref, "minus_fresh_vote": acc - ref,
                "continue_acc": acc_cont, "continue_cost": cost_cont, "minus_continue": acc - acc_cont,
                "restart_rate": rate, "cost_inside_frontier": inside}
    est = one(pids)
    rng = np.random.default_rng(seed)
    bs = [one(list(rng.choice(pids, len(pids)))) for _ in range(B)]
    out = {k: (bool(v) if k == "cost_inside_frontier" else float(v)) for k, v in est.items()}
    for k in ("acc", "minus_fresh_vote", "minus_continue", "cost"):
        out[k + "_ci95"] = [float(x) for x in np.percentile([b[k] for b in bs], [2.5, 97.5])]
    out.update(j=j, decision_tokens_charged=not free, n_problems=len(pids), n_prefixes=sum(len(probs[q]) for q in pids))
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("e1", "out"):
        ap.add_argument(f"--{k}", required=True)
    for k in ("e2", "e2-out", "bank"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--cut", type=int)
    ap.add_argument("--k", type=int)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--j", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    probs = load_bank(a.e1, a.bank, a.cut, a.k) if a.bank else load_reach(a.e1, a.e2, a.e2_out)
    res = {f"j{j}": run(probs, j, B=a.boot) for j in a.j}
    # the prize for a reader as informative as j re-runs that generates nothing
    res.update({f"j{j}_free": run(probs, j, B=a.boot, free=True) for j in a.j})
    json.dump(res, open(a.out, "w"), indent=1)
    print({k: round(100 * v["minus_fresh_vote"], 1) for k, v in res.items()})


if __name__ == "__main__":
    main()
