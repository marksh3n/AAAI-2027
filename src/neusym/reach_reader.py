# a cheap reader as the restart rule, every token charged: restart iff the reader's predicted continuation accuracy
# (logistic calibration fitted on other problems, 5 grouped folds) is below the fresh-trace rate r_D, the rule
# reach_cost.py gives the re-runs; scored against fresh traces + majority vote at the same mean cost.
# "none" calibrates a constant (the rule then uses r_D alone); "all" combines every scalar reader. Each rule is also
# reported with a restart margin (restart iff p < r_D - m) chosen on the other problems (5 folds), and the re-run
# rules of reach_cost.py get the same tuning, so the reachable ceiling and the readers share one rule.
#   python src/neusym/reach_reader.py --e1 <e1 sources> --e2 <e2 prefixes> --e2-out <e2 out> \
#       --readers name=path:field[:cost] [...] [--states-e2 dir --states-train dirs --train-sources tag=file,...] --out json
import argparse
import itertools
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_run import natural, probe_readers, scores  # noqa: E402
from policy import at_cost, load_reach, restart_frontier  # noqa: E402
from reach_cost import prefix_policy, run  # noqa: E402

MARGINS = np.round(np.arange(-1.0, 0.51, 0.05), 2)


def calibrate(F, groups, Y, folds=5):
    # F: (n, m) reader values (nan allowed), Y: (n, K) re-run outcomes -> out-of-fold P(continuation correct)
    p = np.zeros(len(F))
    for tr, te in GroupKFold(folds).split(F, Y, groups):
        med = np.nanmedian(F[tr], 0)
        Xtr, Xte = np.where(np.isnan(F[tr]), med, F[tr]), np.where(np.isnan(F[te]), med, F[te])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        k = Y.shape[1]
        m = LogisticRegression(C=1.0).fit(np.repeat(Xtr, k, 0), Y[tr].reshape(-1))
        p[te] = m.predict_proba(Xte)[:, 1]
    return p


def gain(per, fr, qs):
    m = np.mean([per[q] for q in qs], 0)
    return m[0] - at_cost([fr[q] for q in qs], m[1])[0]


def tuned(by_m, fr, folds=5, seed=0):
    # by_m: {margin: {problem: row}} -> rows with each fold's margin chosen on the other folds, and the margins
    qs = sorted(fr)
    fold = {q: i % folds for i, q in enumerate(np.random.default_rng(seed).permutation(qs))}
    per, chosen = {}, []
    for k in range(folds):
        m = max(MARGINS, key=lambda m: gain(by_m[m], fr, [q for q in qs if fold[q] != k]))
        chosen.append(float(m))
        per.update({q: by_m[m][q] for q in qs if fold[q] == k})
    return per, chosen


def prefix_rule(traces, t, cut, cont, source_ok, pid, p, cost, margin=0.0):
    others = [x for i, x in enumerate(traces) if i != t]
    n = len(others)
    splits = [c for k in (n // 2, n - n // 2) for c in itertools.combinations(range(n), k)]
    pB, tok_cont = np.mean([c[1] for c in cont]), np.mean([c[2] for c in cont])
    rows = []
    for D in splits:
        E = [others[i] for i in range(n) if i not in D]
        rD = np.mean([others[i][1] for i in D])
        rE, tok_new = np.mean([e[1] for e in E]), np.mean([e[2] for e in E])
        go = p < rD - margin
        rows.append((rE if go else pB, cut + cost + (tok_new if go else tok_cont), pB, cut + tok_cont, go))
    return np.mean(rows, 0)


def main():
    ap = argparse.ArgumentParser()
    for k in ("e1", "e2", "e2-out", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--readers", nargs="*", default=[], help="name=path:field[:generated tokens charged, default 0]")
    ap.add_argument("--states-e2")
    ap.add_argument("--states-train")
    ap.add_argument("--train-sources")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--j", type=int, nargs="*", default=[1, 3], help="re-run rules to report alongside")
    a = ap.parse_args()
    rows, g, Y = natural(list(map(json.loads, open(a.e2))), a.e2_out)
    ids = [p["prefix_id"] for p in rows]
    vals, cost = {}, {}
    for spec in a.readers:
        name, rest = spec.split("=", 1)
        parts = rest.split(":")
        c = float(parts.pop()) if len(parts) == 3 else 0.0
        sc = scores(parts[0], parts[1])
        vals[name], cost[name] = np.array([sc.get(i, np.nan) for i in ids]), c
    scalar = list(vals)
    if a.states_e2:
        pr, _, _ = probe_readers(rows, g, Y, a.states_e2, None, a.states_train, a.train_sources)
        for name, sc in pr.items():
            vals[name], cost[name] = np.array([sc[i] for i in ids]), 0.0
    F = {n: v[:, None] for n, v in vals.items()}
    F["none"], cost["none"] = np.zeros((len(ids), 1)), 0.0
    if len(scalar) > 1:
        F["all"] = np.stack([vals[n] for n in scalar], 1)
        cost["all"] = max(cost[n] for n in scalar)
    probs = load_reach(a.e1, a.e2, a.e2_out, with_ids=True)
    at = {i: k for k, i in enumerate(ids)}
    fr = {q: restart_frontier(probs[q][0][0]) for q in probs}
    res = {}

    def report(name, by_m, **info):
        for kind, (per, chosen) in (("m0", (by_m[0.0], [0.0])), ("tuned", tuned(by_m, fr))):
            r = res[f"{name}/{kind}"] = run(probs, None, B=a.boot, per=per)
            r.update(margins=chosen, **info)
            print(f"{name + '/' + kind:28s} vs fresh vote {100 * r['minus_fresh_vote']:+.1f} "
                  f"[{100 * r['minus_fresh_vote_ci95'][0]:+.1f}, {100 * r['minus_fresh_vote_ci95'][1]:+.1f}]  "
                  f"vs continue {100 * r['minus_continue']:+.1f}  restart rate {r['restart_rate']:.2f}  m {chosen}", flush=True)

    for j, free in itertools.product(a.j, (True, False)):
        by_m = {m: {q: np.mean([prefix_policy(*x[:5], j, free, m) for x in probs[q]], 0) for q in probs} for m in MARGINS}
        report(f"reruns{j}" + ("_free" if free else ""), by_m, j=j, decision_tokens_charged=not free)
    for name, X in F.items():
        p = calibrate(X, g, Y)
        by_m = {m: {q: np.mean([prefix_rule(*x, p[at[x[5]]], cost[name], m) for x in probs[q]], 0) for q in probs}
                for m in MARGINS}
        report(name, by_m, generated_tokens_charged=cost[name], decision_tokens_charged=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
