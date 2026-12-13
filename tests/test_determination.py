# determination.py estimators on simulated rollouts with a known r per prefix. plain script, CPU only.
import os, sys
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src", "analysis"))
sys.path.insert(0, os.path.join(ROOT, "src", "probe_cmp"))
import determination as X  # noqa: E402

fails = []


def check(name, cond, extra=None):
    print(f"{'ok  ' if cond else 'FAIL'} {name}{(' -- ' + str(extra)) if extra is not None else ''}")
    if not cond:
        fails.append(name)


rng = np.random.default_rng(0)
P, n = 400, 6
g = np.repeat(np.arange(P), n)
base = rng.uniform(0.2, 0.8, P)[g]
signal = rng.normal(0, 1, len(g))
r = np.clip(base + 0.15 * signal, 0.01, 0.99)
ok = rng.random((len(g), 8)) < r[:, None]
t = pd.DataFrame({"problem_id": g, "trace_id": [f"t{i}" for i in range(len(g))]})
t["ok"] = list(ok)
A, B, _ = X.halves(t)
fix, tot = X.sums(g, A, B), X.total_sums(t)
# truth: within-problem var of r over within-problem var of one outcome
rc = r - pd.Series(r).groupby(g).transform("mean").values
true_fix = (rc ** 2).sum() / (len(g) - P)
q = pd.Series(r).groupby(g).transform("mean").values
true_tot = (true_fix * (len(g) - P) + (r * (1 - r)).sum() * (n - 1) / n) / (len(g) - P)
D = fix.sum() / tot.sum()
check("determined share recovers the simulated one", abs(D - true_fix / true_tot) < 0.03, (round(D, 3), round(true_fix / true_tot, 3)))
cap = lambda x: X.sums(g, x, A).sum() * X.sums(g, x, B).sum() / (X.sums(g, x, x).sum() * fix.sum())
check("capture of the true r is about 1", abs(cap(r) - 1) < 0.1, round(cap(r), 3))
check("capture of noise is about 0", abs(cap(rng.normal(size=len(g)))) < 0.03, round(cap(rng.normal(size=len(g))), 3))
half = signal + rng.normal(0, 1, len(g))
check("capture of signal + equal noise is about 1/2", abs(cap(half) - 0.5) < 0.1, round(cap(half), 3))
check("capture ignores a predictor's per-problem offset", np.isclose(cap(r + 5 * base), cap(r)))


def old_total_sums(t):
    ok = np.stack(t.ok.values).astype(float)
    out = {}
    for p, idx in t.groupby("problem_id").indices.items():
        v, n = ok[idx].ravel(), ok[idx].size
        out[p] = (len(idx) - 1) * v.mean() * (1 - v.mean()) * n / (n - 1)
    return pd.Series(out)


def clustered(m, K=6, P=300, D=0.4, seed=0):
    # r = q_p +/- delta_p within each problem, so Var(r) / (Var(r) + E[r(1-r)]) = D exactly
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.3, 0.7, P)
    d = np.sqrt(D * q * (1 - q))
    g = np.repeat(np.arange(P), m)
    r = q[g] + d[g] * rng.choice([-1, 1], len(g))
    t = pd.DataFrame({"problem_id": g, "trace_id": np.arange(len(g))})
    t["ok"] = list(rng.random((len(g), K)) < r[:, None])
    return t


def mean_d(total, m, reps=300):
    ds = []
    for s in range(reps):
        t = clustered(m, seed=s)
        A, B, _ = X.halves(t)
        ds.append(X.sums(t.problem_id.values, A, B).sum() / total(t).sum())
    return np.mean(ds)


for m in (2, 3, 4):
    new, old = mean_d(X.total_sums, m), mean_d(old_total_sums, m)
    check(f"D = 0.4 recovered at m = {m}, K = 6", abs(new - 0.4) < 0.01, round(new, 4))
    check(f"pooled denominator misses D = 0.4 at m = {m}, K = 6", abs(old - 0.4) > 0.01, round(old, 4))
t = clustered(3)
A, B, _ = X.halves(t)
check("halves split K = 6 as 3 + 3", np.allclose(A, np.stack(t.ok.values)[:, :3].mean(1)))
check("total_sums takes the caller's halves",
      np.allclose(X.total_sums(t, A, B), X.total_sums(t)) and not np.allclose(X.total_sums(t, B, B), X.total_sums(t)))

print(f"\n{'all passed' if not fails else f'{len(fails)} FAILED: {fails}'}")
sys.exit(1 if fails else 0)
