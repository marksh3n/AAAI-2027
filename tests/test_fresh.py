# fresh.py end to end on simulated sources and states: a state that carries the outcome within problems must beat
# random restarts, one that carries only difficulty must not. plain script, CPU only.
import json, os, subprocess, sys, tempfile
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
fails = []


def check(name, cond, extra=None):
    print(f"{'ok  ' if cond else 'FAIL'} {name}{(' -- ' + str(extra)) if extra is not None else ''}")
    if not cond:
        fails.append(name)


def simulate(tmp, within, seed=0, P=150, n=6, d=8):
    rng = np.random.default_rng(seed)
    src, feats, acts = [], [], []
    for p in range(P):
        diff = rng.normal()
        samples = []
        for j in range(n):
            z = rng.normal()
            ok = rng.random() < 1 / (1 + np.exp(-(0.5 - diff - (2.5 * z if within else 0))))
            n_gen = int(rng.integers(2000, 14000)) if ok else int(rng.integers(3000, 20000))
            trunc = (not ok) and rng.random() < 0.05
            n_gen = 32768 if trunc else n_gen
            samples.append({"sample_idx": j, "correct": bool(ok), "n_gen": n_gen, "truncated": trunc,
                            "answer": "1" if ok else str(rng.integers(2, 5))})
            if n_gen > 4096:
                v = rng.normal(size=d)
                v[0] += 4 * diff
                v[1] += 3 * z if within else 0
                feats.append({"trace_id": f"{p}_{j}", "problem_id": str(p), "checkpoint": 4096, "row": len(acts),
                              "prefix_text": "a\n\nb" * int(rng.integers(1, 30))})
                acts.append(v)
        src.append({"problem_id": p, "round": 0, "samples": samples})
    src.append({"problem_id": P, "round": 0, "samples": src[0]["samples"][:3]})  # unfinished problem, dropped
    os.makedirs(f"{tmp}/feats", exist_ok=True)
    with open(f"{tmp}/sources.jsonl", "w") as f:
        for r in src:
            f.write(json.dumps(r) + "\n")
    pd.DataFrame(feats).to_parquet(f"{tmp}/feats/feats.parquet")
    np.save(f"{tmp}/feats/acts_L20.npy", np.array(acts, np.float16))


res = {}
for within in (True, False):
    tmp = tempfile.mkdtemp()
    simulate(tmp, within)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "src", "analysis", "fresh.py"), "--sources",
                          f"{tmp}/sources.jsonl", "--feats", f"{tmp}/feats", "--out", f"{tmp}/out"],
                         capture_output=True, text=True)
    if out.returncode:
        print(out.stderr[-2000:])
    check(f"runs (within={within})", out.returncode == 0)
    s = json.load(open(f"{tmp}/out/summary.json"))
    t = pd.read_csv(f"{tmp}/out/equal_compute.csv").set_index("policy")
    res[within] = (s, t)
    check(f"unfinished problem dropped (within={within})", s["info"]["problems"] == 150, s["info"]["problems"])

(sw, tw), (sd, td) = res[True], res[False]
check("outcome state: within-problem AUROC well above chance", sw["discrimination"]["probe"]["within"] > 0.65,
      round(sw["discrimination"]["probe"]["within"], 3))
check("difficulty state: within-problem AUROC near chance", abs(sd["discrimination"]["probe"]["within"] - 0.5) < 0.07,
      round(sd["discrimination"]["probe"]["within"], 3))
check("difficulty state: pooled above within", sd["discrimination"]["probe"]["gap"] > 0.05,
      round(sd["discrimination"]["probe"]["gap"], 3))
pw = tw.loc["probe(q0.25) minus random(q0.25)", "vs_envelope_pp"]
check("outcome state: probe restarts beat random", pw > 0.5, round(pw, 2))
ow = tw.loc["oracle minus random(q_oracle)", "lo"]
check("oracle beats random with room", ow > 0, round(ow, 2))
check("maj@1 sits on the envelope", abs(tw.loc["maj@1", "vs_envelope_pp"]) < 1e-9)
print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
