import os, sys

import numpy as np
from scipy.special import expit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "neusym"))
import audit as AU  # noqa: E402
import policy as PO  # noqa: E402


def world(signal, K=12, n=150, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for q in range(n):
        r = rng.uniform(0.2, 0.8)
        ps = np.clip(r + rng.normal(0, 0.3, 6), 0.02, 0.98) if signal else np.full(6, r)
        tr = [(None, bool(rng.random() < ps[i]), int(rng.integers(3000, 9000))) for i in range(6)]
        out[q] = [(tr, int(t), 4096, [(None, bool(rng.random() < ps[t]), 3000) for _ in range(K)], tr[t][1])
                  for t in rng.choice(6, 3, replace=False)]
    return out


def test_reach_finds_planted_value():
    r = PO.reach(world(True), B=200)
    assert r["reach_minus_random_ci95"][0] > 0 and r["reach_gain"] <= r["hindsight_gain"] + 0.03


def test_reach_unbiased_without_signal():
    r = PO.reach(world(False), B=200)
    lo, hi = r["reach_gain_ci95"]
    assert lo < 0 < hi and abs(r["reach_gain"]) < 0.02


def test_perm_null_separates_signal_from_noise():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(80), 4)
    s = rng.normal(size=len(g))
    Y = (rng.random((len(g), 12)) < expit(rng.normal(size=80)[g] + 1.2 * s)[:, None]).astype(float)
    assert AU.perm_null(g, s + rng.normal(size=len(g)), Y, 300)["p"] < 0.01
    assert AU.perm_null(g, rng.normal(size=len(g)), Y, 300)["p"] > 0.05


def test_within_perm_keeps_problems():
    g = np.repeat(np.arange(10), 3)
    idx = AU.within_perm(g, np.random.default_rng(0))
    assert (g[idx] == g).all() and sorted(idx) == list(range(30))


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("pass", n)
