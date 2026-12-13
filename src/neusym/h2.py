# H2 and H2b from the injection runs (pre-registration §3): one logged run
#   per site: successes of K for author (M) and peer (P) on clean / consequential / operand
#   H2   delta_M - delta_P (harm.contrast), reading by the pre-registered rules
#   H2b  phi_cons - phi_operand for M, paired by site, problem-cluster bootstrap
#   python src/neusym/h2.py --sites sites.jsonl --author-out inject_author_out.jsonl --peer-out inject_peer_out.jsonl --out h2.json
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harm as H  # noqa: E402

K = 6


def successes(path, strip=""):
    out = {}
    for r in map(json.loads, open(path)):
        pid = r["prefix_id"][len(strip):] if r["prefix_id"].startswith(strip) else r["prefix_id"]
        _, trace, v = pid.split("/")
        assert len(r["samples"]) == K, pid
        out[trace, v] = sum(bool(s["correct"]) for s in r["samples"])
    return out


def table(sites, a, p):
    rows = []
    for s in sites:
        t = s["trace_id"]
        if all((t, v) in a and (t, v) in p for v in ("clean", "consequential")):
            rows.append([int(s["problem_id"]), a[t, "clean"], a[t, "consequential"], p[t, "clean"], p[t, "consequential"],
                         a.get((t, "operand"), np.nan), p.get((t, "operand"), np.nan)])
    return np.array(rows, float)


def reading(lo, hi):
    if lo > 0:
        return "author pays more"
    if hi < 0:
        return "peer pays more"
    return "no difference detected" + (" (small at most)" if -0.15 <= lo and hi <= 0.15 else "")


def h2b(d, B=2000, seed=0):
    d = d[~np.isnan(d[:, 5])]
    def one(x):
        return H.phi(x[:, 1], x[:, 2]) - H.phi(x[:, 1], x[:, 5])
    probs = np.unique(d[:, 0])
    rows = {q: np.flatnonzero(d[:, 0] == q) for q in probs}
    rng = np.random.default_rng(seed)
    boot = np.array([one(d[np.concatenate([rows[q] for q in rng.choice(probs, len(probs))])]) for _ in range(B)])
    return {"diff": float(one(d)), "phi_cons": float(H.phi(d[:, 1], d[:, 2])), "phi_operand": float(H.phi(d[:, 1], d[:, 5])),
            "ci95": list(map(float, np.percentile(boot, [2.5, 97.5]))), "p_one_sided": float((boot <= 0).mean()),
            "n_sites": len(d)}


def main():
    ap = argparse.ArgumentParser()
    for k in ("sites", "author-out", "peer-out", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--peer-tag", default="peer/", help="prefix of the peer's prefix ids (llama/ for the Llama-8B peer)")
    a = ap.parse_args()
    sites = list(map(json.loads, open(a.sites)))
    d = table(sites, successes(a.author_out), successes(a.peer_out, a.peer_tag))
    c = H.contrast(d[:, :5], K, B=a.boot)
    res = {"n_sites": len(d), "n_problems": len(np.unique(d[:, 0])),
           "H2": {**{k: (list(map(float, v)) if isinstance(v, list) else float(v)) for k, v in c.items()},
                  "reading": reading(*c["gap_ci"])},
           "H2b": h2b(d, a.boot),
           "rates": {k: float(d[:, i].sum() / (K * len(d))) for i, k in
                     enumerate(["M_clean", "M_cons", "P_clean", "P_cons"], 1)}}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
