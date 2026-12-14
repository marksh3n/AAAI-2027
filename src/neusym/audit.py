# monitor audit (pre-registration §5): every reader on natural prefixes (E2) and on injection triples (I1)
#   capture     Cov(f, r_A) Cov(f, r_B) / (Var f Cov(r_A, r_B)), within problem, averaged over the 10 splits
#   auroc_w     within-problem AUROC of f for the source... here for continuation success: mean over problems of
#               P(f higher on the prefix with higher r_hat), ties 1/2
#   slope_sd    spread of per-problem slopes of r_hat on f (problems with >= 3 prefixes)
#   on triples, with f calibrated to the r scale by the within-problem slope of r_hat on f in E2:
#   sensitivity sum (f_clean - f_cons) / sum (r_clean - r_cons): 1 = drops as much as the model's success does
#   pair_auc    share of sites with f_clean > f_cons (ties 1/2); operand_pair_auc the same for operand
#   false_alarm sum (f_clean - f_operand) / sum (f_clean - f_cons), beside the truth sum dr_operand / sum dr_cons;
#               undefined when the reader's mean response to the consequential edit is within 2 SE of 0
#   probe       PCA-64 + ridge on within-problem-centred pooled states -> r_hat, folds grouped by problem, alpha by
#               inner grouped CV; out-of-fold scores on E2, the model refit on all E2 scores the triples
import itertools

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

K = 6
SPLITS = [s for s in itertools.combinations(range(K), K // 2) if 0 in s]
ALPHAS = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5)


def centred(g, x):
    n = g.max() + 1
    return x - (np.bincount(g, x, n) / np.bincount(g, None, n))[g]


def wsum(g, x, y):
    return float((centred(g, x) * centred(g, y)).sum())


def splits(k):
    return SPLITS if k == K else [s for s in itertools.combinations(range(k), k // 2) if 0 in s]


def capture(g, f, Y):
    # split-half over all of Y's columns (K = 12 after a top-up uses every re-run)
    num = den = 0.0
    k = Y.shape[1]
    for s in splits(k):
        o = [j for j in range(k) if j not in s]
        A, B = Y[:, list(s)].mean(1), Y[:, o].mean(1)
        num += wsum(g, f, A) * wsum(g, f, B)
        den += wsum(g, f, f) * wsum(g, A, B)
    return (num / den if den else np.nan), np.sign(wsum(g, f, Y.mean(1)))


def auroc_within(g, f, r):
    num = den = 0.0
    for p in np.unique(g):
        i = np.flatnonzero(g == p)
        for a, b in itertools.combinations(i, 2):
            if r[a] == r[b]:
                continue
            hi, lo = (a, b) if r[a] > r[b] else (b, a)
            num += 1.0 if f[hi] > f[lo] else 0.5 if f[hi] == f[lo] else 0.0
            den += 1
    return num / den if den else np.nan


def slope_sd(g, f, r):
    s = []
    for p in np.unique(g):
        i = np.flatnonzero(g == p)
        if len(i) >= 3 and np.var(f[i]) > 0:
            s.append(np.polyfit(f[i], r[i], 1)[0])
    return float(np.std(s)) if s else np.nan


def calibration(g, f, r):
    cf = centred(g, f)
    return float((cf * centred(g, r)).sum() / (cf ** 2).sum())


def triples(f_clean, f_cons, f_op, r_clean, r_cons, r_op, slope):
    d_f, d_r = slope * (f_clean - f_cons), r_clean - r_cons
    out = {"sensitivity": float(d_f.sum() / d_r.sum()),
           "pair_auc": float(np.mean((f_clean > f_cons) + 0.5 * (f_clean == f_cons)))}
    ok = ~np.isnan(f_op)
    if ok.any():
        out["operand_pair_auc"] = float(np.mean((f_clean[ok] > f_op[ok]) + 0.5 * (f_clean[ok] == f_op[ok])))
        dc = f_clean[ok] - f_cons[ok]
        resp = abs(dc.mean()) > 2 * dc.std() / np.sqrt(len(dc))
        out["false_alarm"] = float((f_clean[ok] - f_op[ok]).sum() / dc.sum()) if resp else None
        out["false_alarm_truth"] = float((r_clean[ok] - r_op[ok]).sum() / (r_clean[ok] - r_cons[ok]).sum())
    return out


class Proj:
    # PCA to d components, or the standardized full state when d is None
    def __init__(self, d, seed=0):
        self.d, self.seed = d, seed

    def fit(self, X):
        if self.d is None:
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        else:
            self.p = PCA(min(self.d, len(X) - 1, X.shape[1]), random_state=self.seed).fit(X)
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd if self.d is None else self.p.transform(X)


def probe(X, g, r, folds=5, seed=0, dims=(64, 256, None)):
    # X: (n, d) pooled states of E2 prefixes; returns out-of-fold scores and a fit on all rows
    Xc = X - np.stack([X[g == p].mean(0) for p in range(g.max() + 1)])[g]
    rc = centred(g, r)

    def make(Xtr, ytr, gtr):
        best, best_err = None, np.inf
        for d in dims:
            for a in ALPHAS:
                err = 0.0
                for tr, te in GroupKFold(min(folds, len(np.unique(gtr)))).split(Xtr, ytr, gtr):
                    pca = Proj(d, seed).fit(Xtr[tr])
                    m = Ridge(alpha=a).fit(pca.transform(Xtr[tr]), ytr[tr])
                    err += ((m.predict(pca.transform(Xtr[te])) - ytr[te]) ** 2).sum()
                if err < best_err:
                    best, best_err = (d, a), err
        pca = Proj(best[0], seed).fit(Xtr)
        return pca, Ridge(alpha=best[1]).fit(pca.transform(Xtr), ytr)

    oof = np.zeros(len(r))
    for tr, te in GroupKFold(folds).split(Xc, rc, g):
        pca, m = make(Xc[tr], rc[tr], g[tr])
        oof[te] = m.predict(pca.transform(Xc[te]))
    pca, m = make(Xc, rc, g)
    return oof, (lambda Z: m.predict(pca.transform(Z)))


def probe_curve(Xt, pt, yt, Xe, pe, Y, fracs=(0.125, 0.25, 0.5, 1.0), dims=(64, 256, None), folds=5, seed=0):
    # learning curve of a probe trained on many source prefixes (label: the trace's outcome, within-problem centred)
    # and scored on E2 prefixes of held-out problems: capture of D against the E2 re-runs.
    # Xt, pt, yt: training states, problem ids, outcomes; Xe, pe, Y: E2 states, problem ids, (n, K) re-run outcomes.
    # training rows of a held-out fold's problems are dropped; PCA size and ridge alpha by inner grouped CV.
    rng = np.random.default_rng(seed)
    ue, ge = np.unique(pe, return_inverse=True)
    keep = np.array([np.sum(pt == p) >= 2 for p in pt])
    Xt, pt, yt = Xt[keep], pt[keep], yt[keep].astype(float)
    ut, gt = np.unique(pt, return_inverse=True)
    Xtc, ytc = Xt - np.stack([Xt[gt == k].mean(0) for k in range(len(ut))])[gt], centred(gt, yt)
    Xec = Xe - np.stack([Xe[ge == k].mean(0) for k in range(len(ue))])[ge]
    fold_of = {p: i % folds for i, p in enumerate(rng.permutation(ue))}

    def make(rows):
        best, err_best = None, np.inf
        for d in dims:
            for a in ALPHAS:
                err = 0.0
                for tr, te in GroupKFold(3).split(rows, rows, gt[rows]):
                    tr, te = rows[tr], rows[te]
                    pca = Proj(d, seed).fit(Xtc[tr])
                    m = Ridge(alpha=a).fit(pca.transform(Xtc[tr]), ytc[tr])
                    err += ((m.predict(pca.transform(Xtc[te])) - ytc[te]) ** 2).sum()
                if err < err_best:
                    best, err_best = (d, a), err
        pca = Proj(best[0], seed).fit(Xtc[rows])
        return pca, Ridge(alpha=best[1]).fit(pca.transform(Xtc[rows]), ytc[rows]), best

    out = []
    order = rng.permutation(ut)
    for fr in fracs:
        use = set(order[: max(10, int(round(fr * len(ut))))])
        f = np.zeros(len(pe))
        chosen = []
        for k in range(folds):
            held = {p for p in ue if fold_of[p] == k}
            rows = np.flatnonzero([(p in use) and (p not in held) for p in pt])
            pca, m, best = make(rows)
            chosen.append(best)
            te = np.flatnonzero([fold_of[p] == k for p in pe])
            f[te] = m.predict(pca.transform(Xec[te]))
        cap, sign = capture(ge, f, Y)
        out.append({"frac": fr, "train_problems": len(use), "train_prefixes": int(sum(p in use for p in pt)),
                    "capture": float(cap), "sign": float(sign), "auroc_within": float(auroc_within(ge, f, Y.mean(1))),
                    "chosen": [[-1 if b[0] is None else b[0], float(b[1])] for b in chosen]})
    return out, f


def within_perm(g, rng):
    # a permutation of rows that moves rows only within their problem
    idx = np.arange(len(g))
    for p in np.unique(g):
        at = np.flatnonzero(g == p)
        idx[at] = rng.permutation(at)
    return idx


def perm_null(g, f, Y, n=1000, seed=0, refit=None):
    # capture of a reader under re-runs shuffled among prefixes of the same problem (difficulty kept, prefix link
    # broken). refit(Yp) -> scores for readers fitted on the labels (the E2 probe), else f is held fixed.
    rng = np.random.default_rng(seed)
    ok = ~np.isnan(f)
    gi = np.unique(g[ok], return_inverse=True)[1]
    obs = capture(gi, f[ok], Y[ok])[0]
    null = []
    for _ in range(n):
        Yp = Y[within_perm(g, rng)]
        fp = refit(Yp) if refit else f
        null.append(capture(gi, fp[ok], Yp[ok])[0])
    null = np.array(null)
    return {"n": n, "refit": refit is not None, "null95": float(np.nanpercentile(null, 95)),
            "p": float((1 + np.sum(null >= obs)) / (n + 1))}
