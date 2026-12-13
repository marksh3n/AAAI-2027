# S6 (pre-registration §6): branch vs restart at equal compute, mixed problems
#   branch   one E1 prefix at c_p continued K times, majority vote; cost c_p + all continuation tokens;
#            averaged over the problem's E2 prefixes
#   restart  maj@k over the problem's E1 traces (all k-subsets), cost k x mean trace tokens; the restart frontier
#            is interpolated linearly in cost at the branch's mean cost (pooled over problems)
#   test     branch - restart > 0, problem-cluster bootstrap; votes: plurality answer, ties split evenly
#   python src/neusym/policy.py --e1 <E1 sources.jsonl> --e2 <e2 prefixes> --e2-out <run_rollouts out> --out s6.json
import argparse, itertools, json
from collections import Counter

import numpy as np


def vote(samples):
    # samples: [(answer, correct)]; expected correctness of the plurality answer, ties split evenly
    c = Counter(a for a, _ in samples if a is not None)
    if not c:
        return 0.0
    top = max(c.values())
    winners = [a for a, v in c.items() if v == top]
    right = {a for a, ok in samples if ok}
    return sum(a in right for a in winners) / len(winners)


def restart_frontier(traces):
    # traces: [(answer, correct, tokens)] of one problem -> {k: (accuracy, cost)}
    out = {}
    mean_tok = np.mean([t for *_, t in traces])
    for k in range(1, len(traces) + 1):
        acc = np.mean([vote([(a, c) for a, c, _ in s]) for s in itertools.combinations(traces, k)])
        out[k] = (acc, k * mean_tok)
    return out


def branch(prefixes):
    # prefixes: [(cut, [(answer, correct, tokens)])] of one problem -> (accuracy, cost) averaged over prefixes
    accs = [vote([(a, c) for a, c, _ in cont]) for _, cont in prefixes]
    costs = [cut + sum(t for *_, t in cont) for cut, cont in prefixes]
    return float(np.mean(accs)), float(np.mean(costs))


def at_cost(frontiers, cost):
    # pooled restart accuracy at a given mean cost: interpolate the mean frontier over k
    ks = sorted(set.intersection(*[set(f) for f in frontiers]))
    acc = np.array([np.mean([f[k][0] for f in frontiers]) for k in ks])
    cst = np.array([np.mean([f[k][1] for f in frontiers]) for k in ks])
    return float(np.interp(cost, cst, acc)), bool(cst[0] <= cost <= cst[-1])


def contrast(problems, B=2000, seed=0):
    # problems: {pid: {"restart": frontier, "branch": (acc, cost)}}
    pids = sorted(problems)

    def one(ids):
        acc_b = np.mean([problems[p]["branch"][0] for p in ids])
        cost_b = np.mean([problems[p]["branch"][1] for p in ids])
        acc_r, inside = at_cost([problems[p]["restart"] for p in ids], cost_b)
        return acc_b - acc_r, acc_b, acc_r, cost_b, inside
    est = one(pids)
    rng = np.random.default_rng(seed)
    boot = np.array([one(list(rng.choice(pids, len(pids))))[0] for _ in range(B)])
    return {"diff": est[0], "branch_acc": est[1], "restart_acc": est[2], "cost": est[3], "within_frontier": est[4],
            "ci95": list(np.percentile(boot, [2.5, 97.5])), "p_one_sided": float((boot <= 0).mean()), "n": len(pids)}


def guided(problem, j=2, cap=4096, rng=None):
    # descriptive (Cvg9 Q6): at c_p run j capped re-runs of the prefix; signal = how many finish within the cap
    # (no gold). continue the original trace if at least one does, else restart with a fresh trace.
    # problem: {"traces": [(answer, correct, tokens)], "prefixes": {trace index: (cut, [(answer, correct, tokens)])}}
    # returns (accuracy, mean tokens) averaged over the problem's prefixes and over random re-run subsets
    tr = problem["traces"]
    acc, cost = [], []
    for t, (cut, cont) in problem["prefixes"].items():
        others = [x for i, x in enumerate(tr) if i != t]
        for sub in itertools.combinations(range(len(cont)), j):
            runs = [cont[i] for i in sub]
            spent = cut + sum(min(c[2], cap) for c in runs)
            if any(c[2] <= cap for c in runs):
                acc.append(float(tr[t][1]))
                cost.append(spent + tr[t][2] - cut)
            else:
                acc.append(float(np.mean([o[1] for o in others])))
                cost.append(spent + np.mean([o[2] for o in others]))
    return float(np.mean(acc)), float(np.mean(cost))


def timeout(traces, limit):
    # descriptive: abandon a trace at `limit` tokens if unfinished and start one fresh trace (expected over the pool)
    acc, cost = [], []
    for i, (a, c, n) in enumerate(traces):
        if n <= limit:
            acc.append(float(c))
            cost.append(n)
        else:
            others = [x for k, x in enumerate(traces) if k != i]
            acc.append(float(np.mean([o[1] for o in others])))
            cost.append(limit + np.mean([o[2] for o in others]))
    return float(np.mean(acc)), float(np.mean(cost))


def load(e1, e2, e2_out):
    tr = {}
    for r in map(json.loads, open(e1)):
        for s in r["samples"]:
            tr.setdefault(str(r["problem_id"]), []).append((s.get("answer"), bool(s["correct"]), s["n_gen"]))
    pre = {p["prefix_id"]: p for p in map(json.loads, open(e2))}
    br = {}
    for r in map(json.loads, open(e2_out)):
        p = pre[r["prefix_id"]]
        cont = [(s.get("answer"), bool(s["correct"]), s["n_gen"]) for s in r["samples"]]
        br.setdefault(str(p["problem_id"]), []).append((p["cut_token_idx"], cont))
    return {pid: {"restart": restart_frontier(tr[pid]), "branch": branch(br[pid])} for pid in br if pid in tr}


def main():
    ap = argparse.ArgumentParser()
    for k in ("e1", "e2", "e2-out", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    res = contrast(load(a.e1, a.e2, a.e2_out))
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
