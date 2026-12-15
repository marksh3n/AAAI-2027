# Amendment 7 item 3: no-thinking forced answers against the model's own sampled traces, per problem
#   python src/neusym/contamination.py --forced results/neusym/local/nothink_ds/forced.jsonl \
#       --sources data/neusym/e1_sources.jsonl --out results/neusym/local/contamination_ds.json
import argparse, json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forced", required=True)
    ap.add_argument("--sources", required=True, help="the model's own traces (problem_id, samples[].correct)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    f = {str(r["problem_id"]): bool(r["forced_correct"]) for r in map(json.loads, open(a.forced))}
    acc = {}
    for r in map(json.loads, open(a.sources)):
        acc.setdefault(str(r["problem_id"]), []).extend(bool(s["correct"]) for s in r["samples"])
    q = [p for p in f if p in acc]
    hard = [p for p in q if np.mean(acc[p]) < 0.5]
    res = {"n_problems": len(q), "nothink_accuracy": float(np.mean([f[p] for p in q])),
           "traces_accuracy": float(np.mean([np.mean(acc[p]) for p in q])),
           "n_hard": len(hard), "nothink_accuracy_on_hard": float(np.mean([f[p] for p in hard])) if hard else None,
           "hard": "problems the model's own traces solve less than half the time",
           "nothink_right_traces_never": sorted(p for p in q if f[p] and not any(acc[p]))}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
