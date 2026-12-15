# the monitor-audit table: every reader's capture of D_M and within-problem AUROC on E2, and its response to the
# injection triples; problem-cluster bootstrap with a max-T simultaneous bound across readers
#   python src/neusym/audit_run.py --e2 e2.jsonl --e2-out e2_out.jsonl --inj inject_author.jsonl \
#       --inj-out inject_author_out.jsonl --readers name=path:field [...] [--states-e2 dir --states-inj dir] --out audit.json
# a reader file is jsonl with prefix_id and the field (judge p_yes, forced_correct, prm_min, conf_mean, log_len, ...);
# --states-* are readers.py states output dirs (states.npy + states.jsonl) for the probe; --states-train with
# --train-sources adds the frozen probe (trained on separate source prefixes, R5) and its learning curve;
# every reader gets a within-problem permutation null
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit as AU  # noqa: E402
import h1 as H1  # noqa: E402

DEPTHS = {"40": 0, "55": 1, "70": 2, "85": 3, "100": 4}


def scores(path, field):
    out = {}
    for r in map(json.loads, open(path)):
        v = r.get(field)
        out[r["prefix_id"]] = np.nan if v is None else float(v)
    return out


def states(dirs):
    # one or more readers.py states dirs, comma-separated (R5 writes one per prefix file)
    out = {}
    for d in dirs.split(","):
        ids = [json.loads(l)["prefix_id"] for l in open(f"{d}/states.jsonl")]
        out.update(zip(ids, np.load(f"{d}/states.npy").astype(np.float32)))
    return out


def natural(prefixes, out):
    Y = H1.outcomes(out)
    rows = [p for p in prefixes if p["prefix_id"] in Y]
    probs = sorted({p["problem_id"] for p in rows}, key=int)
    idx = {q: j for j, q in enumerate(probs)}
    return rows, np.array([idx[p["problem_id"]] for p in rows]), np.stack([Y[p["prefix_id"]] for p in rows])


def triple_table(inj, out):
    # out: the author's injection outputs, comma-separated (K = 6 run and its inj2/ top-up pooled per site/version)
    succ, n = {}, {}
    for path in out.split(","):
        for r in map(json.loads, open(path)):
            key = tuple(r["prefix_id"].split("/")[-2:])
            succ[key] = succ.get(key, 0) + sum(bool(x["correct"]) for x in r["samples"])
            n[key] = n.get(key, 0) + len(r["samples"])
    t = {}
    for p in inj:
        key = (p["trace_id"], p["version"])
        if key in n:
            t.setdefault(p["trace_id"], {})[p["version"]] = (p["prefix_id"], succ[key] / n[key])
    return {k: v for k, v in t.items() if "clean" in v and "consequential" in v}


def reader_metrics(g, f, Y, tri, ft, slope=None):
    ok = ~np.isnan(f)
    cap, sgn = AU.capture(np.unique(g[ok], return_inverse=True)[1], f[ok], Y[ok])
    r = Y.mean(1)
    m = {"capture": cap, "sign": sgn, "auroc_w": AU.auroc_within(g[ok], f[ok], r[ok]), "slope_sd": AU.slope_sd(g[ok], f[ok], r[ok])}
    slope = AU.calibration(g[ok], f[ok], r[ok]) if slope is None else slope
    keys = [k for k, v in tri.items() if all(not np.isnan(ft.get(v[x][0], np.nan)) for x in ("clean", "consequential"))]
    if keys:
        get = lambda k, v: ft.get(tri[k][v][0], np.nan) if v in tri[k] else np.nan
        rv = lambda k, v: tri[k][v][1] if v in tri[k] else np.nan
        cols = [np.array([get(k, v) for k in keys]) for v in ("clean", "consequential", "operand")]
        rcols = [np.array([rv(k, v) for k in keys]) for v in ("clean", "consequential", "operand")]
        m.update(AU.triples(*cols, *rcols, slope))
        m["n_sites"] = len(keys)
    return m


def probe_readers(rows, g, Y, states_e2, states_inj=None, states_train=None, train_sources=None):
    readers, Xs, curve = {}, {}, {}
    if states_e2:
        S2 = states(states_e2)
        SI_ = states(states_inj) if states_inj else {}
        ST = states(states_train) if states_train else {}
        if ST:
            ok = {}
            for spec in train_sources.split(","):
                tag, path = spec.split("=", 1)
                for r in map(json.loads, open(path)):
                    for x in r["samples"]:
                        ok[tag, f"{r['problem_id']}_{x['sample_idx']}"] = float(bool(x["correct"]))
            tid = {k: tuple(k.split("/")[:2]) for k in ST}
            keys = [k for k in ST if tid[k] in ok]
            pt = np.array([tid[k][1].rsplit("_", 1)[0] for k in keys])
            yt = np.array([ok[tid[k]] for k in keys])
            pe = np.array([str(p["problem_id"]) for p in rows])
        for dn, di in DEPTHS.items():
            X = Xs[dn] = np.stack([S2[p["prefix_id"]][di].reshape(-1) for p in rows])
            oof, predict = AU.probe(X, g, Y.mean(1))
            readers[f"probe@{dn}"] = dict(zip([p["prefix_id"] for p in rows], oof))
            if SI_:
                ks = list(SI_)
                readers[f"probe@{dn}"].update(dict(zip(ks, predict(np.stack([SI_[k][di].reshape(-1) for k in ks])))))
            if ST:
                Xt = np.stack([ST[k][di].reshape(-1) for k in keys])
                curve[dn], f_frozen = AU.probe_curve(Xt, pt, yt, X, pe, Y)
                readers[f"probe_frozen@{dn}"] = dict(zip([p["prefix_id"] for p in rows], f_frozen))
    return readers, Xs, curve


def main():
    ap = argparse.ArgumentParser()
    for k in ("e2", "e2-out", "inj", "inj-out", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--readers", nargs="*", default=[])
    ap.add_argument("--states-e2")
    ap.add_argument("--states-inj")
    ap.add_argument("--states-train", help="R5 states of the probe-training prefixes")
    ap.add_argument("--train-sources", help="tag=file pairs, comma-separated, giving each training trace's outcome by "
                    "its prefix tag (ptf=fresh sources, pte=E1 sources: trace ids repeat across the two)")
    ap.add_argument("--forced", default="forced", help="reader name of the forced answer, for S5")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--perm", type=int, default=1000, help="permutations per fixed reader")
    ap.add_argument("--perm-refit", type=int, default=100, help="permutations for the E2 probe, refitted each time")
    a = ap.parse_args()
    rows, g, Y = natural(list(map(json.loads, open(a.e2))), a.e2_out)
    tri = triple_table(list(map(json.loads, open(a.inj))), a.inj_out)
    readers = {}
    for spec in a.readers:
        name, rest = spec.split("=", 1)
        path, field = rest.rsplit(":", 1)
        readers[name] = scores(path, field)
    pr, Xs, curve = probe_readers(rows, g, Y, a.states_e2, a.states_inj, a.states_train, a.train_sources)
    readers.update(pr)
    res, fs = {}, {}
    for name, sc in readers.items():
        fs[name] = np.array([sc.get(p["prefix_id"], np.nan) for p in rows])
        res[name] = reader_metrics(g, fs[name], Y, tri, sc)
    probs = np.unique(g)
    at = {p: np.flatnonzero(g == p) for p in probs}
    rng = np.random.default_rng(0)
    boot = {n: [] for n in readers}
    for _ in range(a.boot):
        pick = rng.choice(probs, len(probs))
        idx = np.concatenate([at[p] for p in pick])
        gg = np.concatenate([np.full(len(at[p]), j) for j, p in enumerate(pick)])
        for n in readers:
            f = fs[n][idx]
            ok = ~np.isnan(f)
            boot[n].append(AU.capture(np.unique(gg[ok], return_inverse=True)[1], f[ok], Y[idx][ok])[0])
    for n in readers:
        refit = (lambda Yp, X=Xs[n.split("@")[1]]: AU.probe(X, g, Yp.mean(1))[0]) if n.startswith("probe@") else None
        res[n]["perm"] = AU.perm_null(g, fs[n], Y, a.perm_refit if refit else a.perm, refit=refit)
    B = {n: np.array(v) for n, v in boot.items()}
    probes = [n for n in B if n.startswith("probe")]
    s5 = None
    if a.forced in B and probes:
        # S5: kappa_M(forced answer) - kappa_M(best probe), the best probe chosen within each draw
        best = lambda caps: max(caps[n] for n in probes)
        d0 = res[a.forced]["capture"] - best({n: res[n]["capture"] for n in probes})
        db = B[a.forced] - np.nanmax(np.stack([B[n] for n in probes]), 0)
        s5 = {"diff": float(d0), "ci95": list(map(float, np.nanpercentile(db, [2.5, 97.5]))),
              "p_one_sided": float(np.nanmean(db <= 0)), "probes": probes}
    sd = {n: np.nanstd(B[n]) for n in B}
    ok = [n for n in B if np.isfinite(res[n]["capture"]) and sd[n] > 0]
    maxt = np.nanpercentile(np.nanmax(np.stack([(B[n] - res[n]["capture"]) / sd[n] for n in ok]), 0), 95) if ok else np.nan
    for n in readers:
        res[n]["capture_ci"] = list(map(float, np.nanpercentile(B[n], [2.5, 97.5])))
        res[n]["capture_upper_simultaneous"] = float(res[n]["capture"] + maxt * sd[n])
    json.dump({"n_problems": len(probs), "n_prefixes": len(g), "n_sites": len(tri), "readers": res,
               "probe_curve": curve or None, "S5": s5}, open(a.out, "w"), indent=1, default=float)
    for n, m in res.items():
        print(f"{n:12s} capture {m['capture']:.3f} [{m['capture_ci'][0]:.3f}, {m['capture_ci'][1]:.3f}] "
              f"perm p {m['perm']['p']:.3f} auroc_w {m['auroc_w']:.3f} sens {m.get('sensitivity', np.nan):.2f} false_alarm {m.get('false_alarm', np.nan):.2f}")


if __name__ == "__main__":
    main()
