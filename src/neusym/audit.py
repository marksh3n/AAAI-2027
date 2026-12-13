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
ALPHAS = (1.0, 10.0, 100.0, 1000.0)


def centred(g, x):
    n = g.max() + 1
    return x - (np.bincount(g, x, n) / np.bincount(g, None, n))[g]


def wsum(g, x, y):
    return float((centred(g, x) * centred(g, y)).sum())


def capture(g, f, Y):
    num = den = 0.0
    for s in SPLITS:
        o = [j for j in range(K) if j not in s]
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


def probe(X, g, r, folds=5, seed=0):
    # X: (n, d) pooled states of E2 prefixes; returns out-of-fold scores and a fit on all rows
    Xc = X - np.stack([X[g == p].mean(0) for p in range(g.max() + 1)])[g]
    rc = centred(g, r)

    def make(Xtr, ytr, gtr):
        best, best_err = None, np.inf
        for a in ALPHAS:
            err = 0.0
            for tr, te in GroupKFold(min(folds, len(np.unique(gtr)))).split(Xtr, ytr, gtr):
                pca = PCA(min(64, len(tr) - 1), random_state=seed).fit(Xtr[tr])
                m = Ridge(alpha=a).fit(pca.transform(Xtr[tr]), ytr[tr])
                err += ((m.predict(pca.transform(Xtr[te])) - ytr[te]) ** 2).sum()
            if err < best_err:
                best, best_err = a, err
        pca = PCA(min(64, len(Xtr) - 1), random_state=seed).fit(Xtr)
        return pca, Ridge(alpha=best).fit(pca.transform(Xtr), ytr)

    oof = np.zeros(len(r))
    for tr, te in GroupKFold(folds).split(Xc, rc, g):
        pca, m = make(Xc[tr], rc[tr], g[tr])
        oof[te] = m.predict(pca.transform(Xc[te]))
    pca, m = make(Xc, rc, g)
    return oof, (lambda Z: m.predict(pca.transform(Z)))
