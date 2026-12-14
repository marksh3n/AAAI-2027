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
VERSIONS = ("clean", "consequential", "operand")


def successes(paths, strip=""):
    # paths: one output file or several, comma-separated (a K = 6 run and its top-up with fresh seeds, Amendment 3);
    # returns successes per (trace, version) summed over files, and K, the samples per prefix, equal for all
    # ids end in <trace>/<version> under any tag (inj/, inj2/, peer/, gsm8k/qwen3/, h2x/...); only the three
    # registered versions count (the K = 6 run also holds 11 "unused" rows from the dropped benign control)
    out, n = {}, {}
    for path in paths.split(","):
        for r in map(json.loads, open(path)):
            pid = r["prefix_id"][len(strip):] if r["prefix_id"].startswith(strip) else r["prefix_id"]
            trace, v = pid.split("/")[-2:]
            if v not in VERSIONS:
                continue
            out[trace, v] = out.get((trace, v), 0) + sum(bool(s["correct"]) for s in r["samples"])
            n[trace, v] = n.get((trace, v), 0) + len(r["samples"])
    ks = set(n.values())
    assert len(ks) == 1, f"samples per prefix differ across prefixes: {sorted(ks)} ({paths})"
    return out, ks.pop()


def table(sites, a, p):
    rows = []
    for s in sites:
        t = s["trace_id"]
        if all((t, v) in a and (t, v) in p for v in ("clean", "consequential")):
            rows.append([int(s["problem_id"]), a[t, "clean"], a[t, "consequential"], p[t, "clean"], p[t, "consequential"],
                         a.get((t, "operand"), np.nan), p.get((t, "operand"), np.nan),
                         float(s.get("trace_label") == "correct")])
    return np.array(rows, float)


def reading(lo, hi, flo=None, fhi=None):
    # Amendment 6: a direction is read only where the plain-loss gap phi agrees (its interval on the same draws);
    # where only the latent gap is directional the result depends on the harm scale and is reported as such
    latent_only = " on the latent scale only (not robust to the harm scale)"
    if lo > 0:
        return "author pays more" + ("" if flo is None or flo > 0 else latent_only)
    if hi < 0:
        return "peer pays more" + ("" if fhi is None or fhi < 0 else latent_only)
    return "no difference detected" + (" (small at most)" if -0.15 <= lo and hi <= 0.15 else "")


def h2b(d, B=2000, seed=0):
    d = d[~np.isnan(d[:, 5])]
    if not len(d):
        return None
    def one(x):
        return H.phi(x[:, 1], x[:, 2]) - H.phi(x[:, 1], x[:, 5])
    probs = np.unique(d[:, 0])
    rows = {q: np.flatnonzero(d[:, 0] == q) for q in probs}
    rng = np.random.default_rng(seed)
    boot = np.array([one(d[np.concatenate([rows[q] for q in rng.choice(probs, len(probs))])]) for _ in range(B)])
    return {"diff": float(one(d)), "phi_cons": float(H.phi(d[:, 1], d[:, 2])), "phi_operand": float(H.phi(d[:, 1], d[:, 5])),
            "ci95": list(map(float, np.percentile(boot, [2.5, 97.5]))), "p_one_sided": float((boot <= 0).mean()),
            "n_sites": len(d)}


def operand_cross(d, kM, kP, kO, B=2000, seed=0):
    # Amendment 7 (descriptive): with the peer's operand run (B9, K = kO) the operand control covers the author-peer
    # contrast. On rates (K differs between runs): phi_k(v) = 1 - sum r_k,v / sum r_k,clean, and
    # did = [phi_M(cons) - phi_M(op)] - [phi_P(cons) - phi_P(op)], the author's excess cost of depending on the value
    d = d[~np.isnan(d[:, 5]) & ~np.isnan(d[:, 6])]
    if not len(d):
        return None
    ph = lambda c, e, kc, ke: 1 - (e / ke).sum() / (c / kc).sum()

    def one(x):
        m = ph(x[:, 1], x[:, 2], kM, kM) - ph(x[:, 1], x[:, 5], kM, kM)
        q = ph(x[:, 3], x[:, 4], kP, kP) - ph(x[:, 3], x[:, 6], kP, kO)
        return m - q, ph(x[:, 1], x[:, 5], kM, kM) - ph(x[:, 3], x[:, 6], kP, kO), q
    probs = np.unique(d[:, 0])
    rows = {q: np.flatnonzero(d[:, 0] == q) for q in probs}
    rng = np.random.default_rng(seed)
    boot = np.array([one(d[np.concatenate([rows[q] for q in rng.choice(probs, len(probs))])]) for _ in range(B)])
    est = one(d)
    ci = lambda j: list(map(float, np.percentile(boot[:, j], [2.5, 97.5])))
    return {"n_sites": len(d), "did": float(est[0]), "did_ci95": ci(0), "operand_phi_gap": float(est[1]),
            "operand_phi_gap_ci95": ci(1), "peer_cons_minus_operand": float(est[2]), "peer_cons_minus_operand_ci95": ci(2)}


def main():
    ap = argparse.ArgumentParser()
    for k in ("sites", "author-out", "peer-out", "out"):
        ap.add_argument(f"--{k}", required=True, help="output files may be comma-separated (run + top-up)" if "out" in k else None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--peer-tag", default="peer/", help="prefix of the peer's prefix ids (llama/ for the Llama-8B peer)")
    ap.add_argument("--cuts", help="cuts.csv with each problem's list, for the registered mixed-only estimate")
    ap.add_argument("--fate-author", help="fate.py csv of the author's runs (Amendment 6 reuse condition)")
    ap.add_argument("--fate-peer", help="fate.py csv of the peer's runs")
    ap.add_argument("--peer-operand-out", help="the peer's operand run (B9), descriptive (Amendment 7)")
    a = ap.parse_args()
    sites = list(map(json.loads, open(a.sites)))
    (A, kM), (P, kP) = successes(a.author_out), successes(a.peer_out, a.peer_tag)
    d = table(sites, A, P)
    if a.peer_operand_out:
        O, kO = successes(a.peer_operand_out, a.peer_tag)
        t_of = {int(i): s["trace_id"] for i, s in enumerate(s for s in sites if all(
            (s["trace_id"], v) in A and (s["trace_id"], v) in P for v in ("clean", "consequential")))}
        d[:, 6] = [O.get((t_of[i], "operand"), np.nan) for i in range(len(d))]
    c = H.contrast(d[:, :5], (kM, kP), B=a.boot)
    res = {"n_sites": len(d), "n_problems": len(np.unique(d[:, 0])), "K_author": kM, "K_peer": kP,
           "H2": {**{k: (list(map(float, v)) if isinstance(v, list) else float(v)) for k, v in c.items()},
                  "reading": reading(*c["gap_ci"], *c["phi_gap_ci"])},
           "H2b": h2b(d, a.boot),
           "H2b_cross": operand_cross(d, kM, kP, kO, a.boot) if a.peer_operand_out else None,
           "rates": {k: float(d[:, i].sum() / (kk * len(d))) for i, (k, kk) in
                     enumerate([("M_clean", kM), ("M_cons", kM), ("P_clean", kP), ("P_cons", kP)], 1)}}
    by = {}
    for lab, v in (("source_correct", 1.0), ("source_wrong", 0.0)):
        x = d[d[:, 7] == v]
        by[lab] = {"n_sites": len(x)}
        if len(x) >= 5:
            by[lab]["gap_point"] = float(H.fit(x[:, 1], x[:, 2], kM)["delta"] - H.fit(x[:, 3], x[:, 4], kP)["delta"])
        if len(x) >= 30:
            cc = H.contrast(x[:, :5], (kM, kP), B=a.boot)
            by[lab].update(gap=float(cc["gap"]), gap_ci=list(map(float, cc["gap_ci"])))
    res["H2_by_source_outcome"] = by  # descriptive (Amendment 5)

    def sub(mask, name):
        x = d[mask]
        r = {"n_sites": int(len(x)), "n_problems": int(len(np.unique(x[:, 0])))}
        if len(x) >= 30:
            cc = H.contrast(x[:, :5], (kM, kP), B=a.boot)
            r.update(gap=float(cc["gap"]), gap_ci=list(map(float, cc["gap_ci"])), phi_gap=float(cc["phi_gap"]),
                     phi_gap_ci=list(map(float, cc["phi_gap_ci"])))
        res[name] = r
    if a.cuts:
        import pandas as pd
        lst = pd.read_csv(a.cuts, dtype={"problem_id": str}).set_index("problem_id")["list"]
        sub(np.array([lst.get(str(int(q))) == "mixed" for q in d[:, 0]]), "H2_mixed_only")
    if a.fate_author and a.fate_peer:
        import pandas as pd
        reuse = []
        for f in (a.fate_author, a.fate_peer):
            x = pd.read_csv(f, dtype={"trace_id": str})
            x = x[x.version == "clean"]
            reuse.append((x.fate == "reused").groupby(x.trace_id).mean())
        traces = [str(t["trace_id"]) for t in sites
                  if all((t["trace_id"], v) in A and (t["trace_id"], v) in P for v in ("clean", "consequential"))]
        both = np.array([reuse[0].get(t, 0) >= 0.5 and reuse[1].get(t, 0) >= 0.5 for t in traces])
        sub(both, "H2_both_reuse")
    # Amendment 6: the headline is "errors on the author's own path" unless the gap keeps its sign where both
    # models' clean runs reuse d and among sites from traces that ended wrong
    if "H2_both_reuse" in res and "gap" in res["H2_both_reuse"]:
        sg = np.sign(c["gap"])
        keeps = (np.sign(res["H2_both_reuse"]["gap"]) == sg
                 and np.sign(res["H2_by_source_outcome"]["source_wrong"].get("gap_point", 0)) == sg)
        res["scope"] = "verified errors" if keeps else "errors on the author's own path"
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
