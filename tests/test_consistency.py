# consistency.py on simulated sources with a known between-problem variance. plain script, CPU only.
import json, os, sys, tempfile
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
tmp = tempfile.mkdtemp()
os.environ["E0_DATA"] = tmp
sys.path.insert(0, os.path.join(ROOT, "src", "analysis"))
sys.path.insert(0, os.path.join(ROOT, "src", "probe_cmp"))
import consistency as X  # noqa: E402

fails = []


def check(name, cond, extra=None):
    print(f"{'ok  ' if cond else 'FAIL'} {name}{(' -- ' + str(extra)) if extra is not None else ''}")
    if not cond:
        fails.append(name)


rng = np.random.default_rng(0)
P, n = 3000, 6
p = rng.beta(2, 1, P)  # per-problem success chance; ICC = Var(p) / (E p (1 - E p))
os.makedirs(f"{tmp}/hf")
os.makedirs(f"{tmp}/qwen3")
with open(f"{tmp}/hf/traces_B.jsonl", "w") as f:
    for i in range(P):
        for j in range(n):
            ok = bool(rng.random() < p[i])
            n_gen = int(rng.integers(1000, 12000)) if rng.random() > 0.02 else 32768
            f.write(json.dumps({"trace_id": f"{i}_{j}", "problem_id": i, "is_correct": ok, "n_gen": n_gen}) + "\n")
# qwen3 layout: one record per problem with samples; give one problem only 5 samples (unequal n)
with open(f"{tmp}/qwen3/sources.jsonl", "w") as f:
    for i in range(200):
        m = 5 if i == 0 else n
        f.write(json.dumps({"problem_id": i, "round": 0, "samples": [
            {"sample_idx": j, "correct": bool(rng.random() < p[i]), "n_gen": 5000 + 100 * j, "truncated": False}
            for j in range(m)]}) + "\n")

r = X.run("deepseek", n_boot=200)
pe = 0.98 * p  # 2% of traces hit the limit and count as wrong
icc_true = pe.var() / (pe.mean() * (1 - pe.mean()))
check("ICC recovers the simulated between-problem share", abs(r["icc"]["value"] - icc_true) < 0.03,
      (round(r["icc"]["value"], 3), round(icc_true, 3)))
check("ICC interval covers the truth", r["icc"]["lo"] < icc_true < r["icc"]["hi"])
df = X.model_sources("deepseek")
check("limit-hit traces count as wrong", not df[df.truncated].ok.any())
acc = df.ok.mean()
check("accuracy matches the trace mean", abs(r["accuracy"]["value"] - acc) < 1e-12)
d = r["distribution"]
check("distribution covers every problem", sum(v["problems"] for v in d.values()) == P)
check("wrong attempts add up", sum(v["wrong_attempts"] for v in d.values()) == r["counts"]["wrong"])
exp_dis = np.mean(2 * pe * (1 - pe))
check("pair disagreement estimates 2p(1-p)", abs(r["pair_disagreement"]["value"] - exp_dis) < 0.02,
      (round(r["pair_disagreement"]["value"], 3), round(exp_dis, 3)))

# cohort rule by hand on a tiny frame
import pandas as pd  # noqa: E402
t = pd.DataFrame({"problem_id": ["a"] * 3 + ["b"] * 3 + ["c"] * 2,
                  "ok": [True, False, True, True, True, False, True, False],
                  "n_gen": [5000, 6000, 3000, 5000, 6000, 3000, 32768, 5000],
                  "truncated": [False, False, False, False, False, False, True, False]})
m = X.cohort_mask(t)
check("cohort: past the cut, finished, both outcomes, >= 2", list(m) == [True, True, False, False, False, False, False, False],
      list(m))

q = X.run("qwen3", n_boot=50)
check("unequal attempts per problem handled", q["counts"]["attempts_per_problem"] == {6: 199, 5: 1},
      q["counts"]["attempts_per_problem"])

print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
