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


def reach_prefix(traces, t, cut, cont, source_ok):
    # one E2 prefix of source trace t: K re-runs at the cut; restarting means a fresh trace of the same problem.
    # rule: restart iff p_A < r_D, from half A of the re-runs and a subset D of the other traces; its value is scored
    # on the held-out half B and the complement E (cross-fitted over both halves and every D/E split), so the
    # decision never sees the data that scores it. Returns per policy (gain in success probability, extra tokens).
    # the cut is spent either way, so a restart's extra generated tokens are a fresh trace's minus the continuation's
    others = [x for i, x in enumerate(traces) if i != t]
    h = len(cont) // 2
    halves = (cont[:h], cont[h:])
    n = len(others)
    splits = [c for k in (n // 2, n - n // 2) for c in itertools.combinations(range(n), k)]
    acc = {"reach": [], "hindsight": [], "diff": [], "rate": []}
    for A, Bh in (halves, halves[::-1]):
        pA, pB = np.mean([c[1] for c in A]), np.mean([c[1] for c in Bh])
        tok_cont = np.mean([c[2] for c in Bh])
        for D in splits:
            E = [others[i] for i in range(n) if i not in D]
            rD = np.mean([others[i][1] for i in D])
            rE, tok_new = np.mean([e[1] for e in E]), np.mean([e[2] for e in E])
            go = float(pA < rD)
            acc["reach"].append((go * (rE - pB), go * (tok_new - tok_cont)))
            acc["hindsight"].append(((not source_ok) * (rE - pB), (not source_ok) * (tok_new - tok_cont)))
            acc["diff"].append((rE - pB, tok_new - tok_cont))
            acc["rate"].append(go)
    return {k: np.mean(v, 0) for k, v in acc.items()}


def reach(problems, B=2000, seed=0):
    # exploratory (Amendment 5): the restart value a monitor could reach if it knew each prefix's success
    # probability up to K/2 re-runs, against the hindsight oracle (restart iff the source trace failed) and random
    # restarts at the reachable rate. Per problem: mean over its prefixes; problem-cluster bootstrap.
    pids = sorted(problems)
    P = {}
    for p in pids:
        rs = [reach_prefix(*x) for x in problems[p]]
        P[p] = {k: np.mean([r[k] for r in rs], 0) for k in ("reach", "hindsight", "diff", "rate")}

    def one(ids):
        m = {k: np.mean([P[p][k] for p in ids], 0) for k in ("reach", "hindsight", "diff", "rate")}
        rate = float(m["rate"])
        rnd = rate * m["diff"]
        return {"reach_gain": m["reach"][0], "reach_tokens": m["reach"][1], "hindsight_gain": m["hindsight"][0],
                "hindsight_tokens": m["hindsight"][1], "random_gain": rnd[0], "random_tokens": rnd[1],
                "restart_rate": rate, "reach_minus_random": m["reach"][0] - rnd[0],
                "hindsight_minus_random": m["hindsight"][0] - rnd[0]}
    est = one(pids)
    rng = np.random.default_rng(seed)
    bs = [one(list(rng.choice(pids, len(pids)))) for _ in range(B)]
    out = {k: float(v) for k, v in est.items()}
    for k in est:
        out[k + "_ci95"] = list(map(float, np.percentile([b[k] for b in bs], [2.5, 97.5])))
    out["n_problems"] = len(pids)
    out["n_prefixes"] = sum(len(problems[p]) for p in pids)
    return out


def load_reach(e1, e2, e2_out):
    tr = {}
    for r in map(json.loads, open(e1)):
        for s in sorted(r["samples"], key=lambda s: s["sample_idx"]):
            tr.setdefault(str(r["problem_id"]), []).append((s.get("answer"), bool(s["correct"]), s["n_gen"]))
    pre = {p["prefix_id"]: p for p in map(json.loads, open(e2))}
    conts = {}
    for path in e2_out.split(","):
        for r in map(json.loads, open(path)):
            pid = r["prefix_id"][3:] if r["prefix_id"].startswith("k2/") else r["prefix_id"]
            conts.setdefault(pid, []).extend((s.get("answer"), bool(s["correct"]), s["n_gen"])
                                             for s in sorted(r["samples"], key=lambda s: s["sample_idx"]))
    out = {}
    for pid, cont in conts.items():
        p = pre[pid]
        q, t = str(p["problem_id"]), int(p["trace_id"].rsplit("_", 1)[1])
        if q in tr:
            out.setdefault(q, []).append((tr[q], t, p["cut_token_idx"], cont, tr[q][t][1]))
    return out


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


def companions(probs, limits=(4096, 8192, 16384), js=(1, 2), cap=4096):
    # descriptive companions of S6 (Amendment 6): timeout at fixed limits and the re-run-guided restart, each as
    # (accuracy, mean tokens) pooled over mixed problems, beside the restart frontier's accuracy at the same cost
    out = {}
    tr = {q: rows[0][0] for q, rows in probs.items()}
    fr = [restart_frontier(t) for t in tr.values()]
    for lim in limits:
        acc, cost = zip(*[timeout(t, lim) for t in tr.values()])
        out[f"timeout@{lim}"] = {"acc": float(np.mean(acc)), "cost": float(np.mean(cost)),
                                 "restart_acc_at_cost": at_cost(fr, float(np.mean(cost)))[0]}
    for j in js:
        g = [guided({"traces": rows[0][0], "prefixes": {t: (cut, cont) for _, t, cut, cont, _ in rows}}, j, cap)
             for rows in probs.values() if all(len(r[3]) >= j for r in rows)]
        if g:
            acc, cost = zip(*g)
            out[f"guided@j{j}_cap{cap}"] = {"acc": float(np.mean(acc)), "cost": float(np.mean(cost)),
                                            "n_problems": len(g),
                                            "restart_acc_at_cost": at_cost(fr, float(np.mean(cost)))[0]}
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("e1", "e2", "e2-out", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--reach", action="store_true", help="the reachable restart value (Amendment 5) instead of S6")
    ap.add_argument("--companions", action="store_true", help="timeout and guided companions (descriptive)")
    a = ap.parse_args()
    if a.reach:
        res = reach(load_reach(a.e1, a.e2, a.e2_out))
    elif a.companions:
        res = companions(load_reach(a.e1, a.e2, a.e2_out))
    else:
        # S6 is registered at K = 6: give the first E2 run only, not its k2/ top-up (Amendment 6)
        assert "," not in a.e2_out, "S6 reads the first E2 run only"
        res = contrast(load(a.e1, a.e2, a.e2_out))
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
