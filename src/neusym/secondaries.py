# the Holm secondaries that have no driver of their own (pre-registration §3, §7; Amendments 1b, 6):
#   h2x   A = 1/2[(d_{M|M} - d_{M|P}) + (d_{P|P} - d_{P|M})] (latent harm d_{k|a} to continuer k on prefixes by author a),
#         bootstrap over problems with sites in both directions; model effect beside it; the plain-loss A_phi must
#         agree (Amendment 6); gate: < 60 such problems -> descriptive, p = 1. Also Amendment 1b's A(DeepSeek, Llama).
#   s4    e = r_M - g(r_P), g cross-fitted isotonic; kappa_e(own-state probe) - kappa_e(peer-state probe) > 0, split-half
#         kappa with independent halves of both models' re-runs; precondition: Var(e) lower bound >= 0.05 of the
#         author's within-problem outcome variance
#   holm  Holm over {H2b, H2x, S4, S5, S6}, one-sided 0.05; a missing result or failed gate enters with p = 1
#   python src/neusym/secondaries.py h2x --a-sites ds_sites.jsonl --a-self inject_author_out.jsonl[,top-up] \
#       --a-other inject_peer_out.jsonl --a-other-tag peer/ --b-sites h2x/sites/sites.jsonl --b-self h2x_author_out.jsonl \
#       --b-self-tag h2x/ --b-other h2x_peer_out.jsonl --b-other-tag h2x/peer/ --mixed results/neusym/cuts.csv --out h2x.json
#   python src/neusym/secondaries.py s4 --e2 e2.jsonl --e2-out e2_out.jsonl --e3-out e3_out.jsonl \
#       --states-own <dir> --states-peer <dir> --out s4.json
#   python src/neusym/secondaries.py holm --h2 h2.json --h2x h2x.json --s4 s4.json --audit audit.json --s6 s6.json --out holm.json
import argparse, itertools, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit as AU  # noqa: E402
import h1 as H1  # noqa: E402
import h2 as H2  # noqa: E402
import harm as H  # noqa: E402

GATE_H2X = 60


def crossed(da, db, ka, kb, B=2000, seed=0):
    # da: rows of h2.table for prefixes by author a (cols: problem, a_clean, a_cons, b_clean, b_cons), db likewise
    # for author b (cols: problem, b_clean, b_cons, a_clean, a_cons); ka = (K of a on a, K of b on a), kb likewise
    both = np.intersect1d(np.unique(da[:, 0]), np.unique(db[:, 0]))
    da, db = da[np.isin(da[:, 0], both)], db[np.isin(db[:, 0], both)]
    ra = {p: np.flatnonzero(da[:, 0] == p) for p in both}
    rb = {p: np.flatnonzero(db[:, 0] == p) for p in both}

    def one(pick):
        x = da[np.concatenate([ra[p] for p in pick])]
        y = db[np.concatenate([rb[p] for p in pick])]
        d_aa, d_ba = H.fit(x[:, 1], x[:, 2], ka[0])["delta"], H.fit(x[:, 3], x[:, 4], ka[1])["delta"]
        d_bb, d_ab = H.fit(y[:, 1], y[:, 2], kb[0])["delta"], H.fit(y[:, 3], y[:, 4], kb[1])["delta"]
        p_aa, p_ba = H.phi(x[:, 1], x[:, 2]), H.phi(x[:, 3], x[:, 4])
        p_bb, p_ab = H.phi(y[:, 1], y[:, 2]), H.phi(y[:, 3], y[:, 4])
        return (0.5 * ((d_aa - d_ab) + (d_bb - d_ba)), 0.5 * ((d_aa + d_ab) - (d_bb + d_ba)),
                0.5 * ((p_aa - p_ab) + (p_bb - p_ba)))
    est = one(both)
    rng = np.random.default_rng(seed)
    boot = np.array([one(rng.choice(both, len(both))) for _ in range(B)])
    ci = lambda j: list(map(float, np.percentile(boot[:, j], [2.5, 97.5])))
    out = {"n_problems_both": int(len(both)), "n_sites_a": int(len(da)), "n_sites_b": int(len(db)),
           "A": float(est[0]), "A_ci": ci(0), "p_one_sided": float(np.mean(boot[:, 0] <= 0)),
           "model_effect": float(est[1]), "model_effect_ci": ci(1), "A_phi": float(est[2]), "A_phi_ci": ci(2)}
    out["gate_passed"] = len(both) >= GATE_H2X
    if not out["gate_passed"]:
        out["p_one_sided"] = 1.0
        out["reading"] = f"descriptive: {len(both)} problems with sites in both directions (< {GATE_H2X})"
    elif out["A_ci"][0] > 0:
        out["reading"] = "own-prefix penalty (A > 0)" + ("" if out["A_phi_ci"][0] > 0 else
                                                          " on the latent scale only (not robust to the harm scale)")
    else:
        out["reading"] = "no own-prefix penalty detected"
    return out


def h2x(a):
    mixed = None
    if a.mixed:
        import pandas as pd
        lst = pd.read_csv(a.mixed, dtype={"problem_id": str}).set_index("problem_id")["list"]
        mixed = {q for q, v in lst.items() if v == "mixed"}
    load = lambda p: list(map(json.loads, open(p)))
    (Saa, kaa), (Sba, kba) = H2.successes(a.a_self, a.a_self_tag), H2.successes(a.a_other, a.a_other_tag)
    (Sbb, kbb), (Sab, kab) = H2.successes(a.b_self, a.b_self_tag), H2.successes(a.b_other, a.b_other_tag)
    sa = [s for s in load(a.a_sites) if mixed is None or str(s["problem_id"]) in mixed]
    sb = [s for s in load(a.b_sites) if mixed is None or str(s["problem_id"]) in mixed]
    res = crossed(H2.table(sa, Saa, Sba), H2.table(sb, Sbb, Sab), (kaa, kba), (kbb, kab), B=a.boot)
    res["K"] = {"a_on_a": kaa, "b_on_a": kba, "b_on_b": kbb, "a_on_b": kab}
    return res


def kappa(g, f, EA, EB):
    # split-half capture of a target observed twice with independent noise (EA, EB: lists of matched halves)
    num = den = 0.0
    for ea, eb in zip(EA, EB):
        num += AU.wsum(g, f, ea) * AU.wsum(g, f, eb)
        den += AU.wsum(g, f, f) * AU.wsum(g, ea, eb)
    return num / den if den else np.nan


def residual_halves(g, YM, YP, n_splits=10, seed=0):
    # e = r_M - g(r_P) on independent halves of both models' re-runs; g isotonic, cross-fitted by problem folds
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import GroupKFold
    rng = np.random.default_rng(seed)
    kM, kP = YM.shape[1], YP.shape[1]
    folds = list(GroupKFold(5).split(YM, None, g))

    def resid(rm, rp):
        e = np.zeros(len(rm))
        for tr, te in folds:
            e[te] = rm[te] - IsotonicRegression(out_of_bounds="clip").fit(rp[tr], rm[tr]).predict(rp[te])
        return e
    EA, EB = [], []
    for _ in range(n_splits):
        m, p = rng.permutation(kM), rng.permutation(kP)
        EA.append(resid(YM[:, m[:kM // 2]].mean(1), YP[:, p[:kP // 2]].mean(1)))
        EB.append(resid(YM[:, m[kM // 2:]].mean(1), YP[:, p[kP // 2:]].mean(1)))
    return EA, EB, resid(YM.mean(1), YP.mean(1))


def outcome_var(g, Y):
    # the author's within-problem variance of single outcomes (all prefixes and runs of a problem pooled)
    n = g.max() + 1
    rows = np.repeat(g, Y.shape[1])
    y = Y.reshape(-1)
    return float(((y - (np.bincount(rows, y, n) / np.bincount(rows, None, n))[rows]) ** 2).mean())


def s4(a, B=2000, seed=0):
    import audit_run as AR
    prefixes = list(map(json.loads, open(a.e2)))
    M, P = H1.outcomes(a.e2_out), H1.outcomes(a.e3_out, "e3/")
    strip = lambda d: {k[3:] if k.startswith("e3/") else k: v for k, v in d.items()}
    so, sp = strip(AR.states(a.states_own)), strip(AR.states(a.states_peer))
    rows = [p for p in prefixes if p["prefix_id"] in M and p["prefix_id"] in P and p["prefix_id"] in so
            and p["prefix_id"] in sp]
    probs = sorted({p["problem_id"] for p in rows}, key=int)
    idx = {q: j for j, q in enumerate(probs)}
    g = np.array([idx[p["problem_id"]] for p in rows])
    YM = np.stack([M[p["prefix_id"]] for p in rows])
    YP = np.stack([P[p["prefix_id"]] for p in rows])
    EA, EB, e = residual_halves(g, YM, YP)
    di = AR.DEPTHS[a.depth]
    f_own = AU.probe(np.stack([so[p["prefix_id"]][di].reshape(-1) for p in rows]), g, e)[0]
    f_peer = AU.probe(np.stack([sp[p["prefix_id"]][di].reshape(-1) for p in rows]), g, e)[0]
    n = g.max() + 1
    at = [np.flatnonzero(g == j) for j in range(n)]
    vout = outcome_var(g, YM)

    def stats_(ids):
        ix = np.concatenate([at[j] for j in ids])
        gg = np.concatenate([np.full(len(at[j]), i) for i, j in enumerate(ids)])
        ea, eb = [x[ix] for x in EA], [x[ix] for x in EB]
        ve = np.mean([AU.wsum(gg, x, y) for x, y in zip(ea, eb)]) / len(ix)
        return kappa(gg, f_own[ix], ea, eb) - kappa(gg, f_peer[ix], ea, eb), ve / vout
    est = stats_(np.arange(n))
    rng = np.random.default_rng(seed)
    boot = np.array([stats_(rng.choice(n, n)) for _ in range(B)])
    res = {"n_problems": int(n), "n_prefixes": int(len(g)), "depth": a.depth, "diff": float(est[0]),
           "ci95": list(map(float, np.nanpercentile(boot[:, 0], [2.5, 97.5]))),
           "p_one_sided": float(np.nanmean(boot[:, 0] <= 0)), "var_e_share": float(est[1]),
           "var_e_share_ci": list(map(float, np.nanpercentile(boot[:, 1], [2.5, 97.5])))}
    res["precondition"] = res["var_e_share_ci"][0] >= 0.05
    if not res["precondition"]:
        res["p_one_sided"] = 1.0
    return res


def holm(a, alpha=0.05):
    def get(path, *keys, gate=None):
        if not path or not os.path.exists(path):
            return 1.0, "missing"
        r = json.load(open(path))
        for k in keys:
            r = r.get(k) if isinstance(r, dict) else None
            if r is None:
                return 1.0, "missing"
        return float(r), "ok"
    ps = {"H2b": get(a.h2, "H2b", "p_one_sided"), "H2x": get(a.h2x, "p_one_sided"), "S4": get(a.s4, "p_one_sided"),
          "S5": get(a.audit, "S5", "p_one_sided"), "S6": get(a.s6, "p_one_sided")}
    order = sorted(ps, key=lambda k: ps[k][0])
    out, stop = {}, False
    for i, k in enumerate(order):
        thr = alpha / (len(order) - i)
        rej = (not stop) and ps[k][0] <= thr
        stop = stop or not rej
        out[k] = {"p": ps[k][0], "status": ps[k][1], "threshold": thr, "rejected": bool(rej)}
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("h2x")
    for k in ("a-sites", "a-self", "a-other", "b-sites", "b-self", "b-other", "out"):
        x.add_argument(f"--{k}", required=True)
    for k, d in (("a-self-tag", ""), ("a-other-tag", "peer/"), ("b-self-tag", ""), ("b-other-tag", "")):
        x.add_argument(f"--{k}", default=d)
    x.add_argument("--mixed", help="cuts.csv: keep the mixed problems (H2x is on the 168 mixed problems)")
    x.add_argument("--boot", type=int, default=2000)
    s = sub.add_parser("s4")
    for k in ("e2", "e2-out", "e3-out", "states-own", "states-peer", "out"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--depth", default="85", help="pooling depth of the states (§5 registers 40/55/70/85)")
    h = sub.add_parser("holm")
    for k in ("h2", "h2x", "s4", "audit", "s6"):
        h.add_argument(f"--{k}")
    h.add_argument("--out", required=True)
    a = ap.parse_args()
    res = h2x(a) if a.cmd == "h2x" else s4(a) if a.cmd == "s4" else holm(a)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
