# A problem-cluster bootstrap draw given as weights (biprobit.cluster_weights) must give the same likelihood as
# the same draw given as duplicated rows, for both models, and must not change the arrays' shape.
import os, sys

import numpy as np
import jax.numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "neusym"))
import biprobit as BP  # noqa: E402


def data(n=12, seed=3):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n), rng.integers(2, 5, n))
    yM = rng.integers(0, BP.K + 1, len(g)).astype(float)
    yP = rng.integers(0, BP.K + 1, len(g)).astype(float)
    return g, yM, yP, n


def duplicated(g, pick):
    rows = {p: np.flatnonzero(g == p) for p in range(g.max() + 1)}
    idx = np.concatenate([rows[p] for p in pick])
    gg = np.concatenate([np.full(len(rows[p]), j) for j, p in enumerate(pick)])
    return idx, gg


def test_weights_match_rng_choice():
    n = 12
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    for _ in range(5):
        pick = a.choice(np.arange(n), n)
        assert np.array_equal(BP.cluster_weights(b, n), np.bincount(pick, minlength=n))


def test_weighted_nll_equals_duplicated_rows():
    g, yM, yP, n = data()
    rng = np.random.default_rng(0)
    for L, x in ((BP.nll, BP.start(g, yM, yP)), (BP.nll_rs, np.append(BP.start(g, yM, yP), np.log(0.3)))):
        for _ in range(3):
            pick = rng.choice(np.arange(n), n)
            idx, gg = duplicated(g, pick)
            w = np.bincount(pick, minlength=n).astype(float)
            old = float(L(jnp.asarray(x), jnp.asarray(gg, dtype=jnp.int32), jnp.asarray(yM[idx]), jnp.asarray(yP[idx]),
                          n, jnp.ones(n)))
            new = float(L(jnp.asarray(x), jnp.asarray(g, dtype=jnp.int32), jnp.asarray(yM), jnp.asarray(yP), n,
                          jnp.asarray(w)))
            assert abs(old - new) < 1e-8 * abs(old)


def test_weighted_fit_equals_duplicated_fit():
    g, yM, yP, n = data()
    pick = np.random.default_rng(1).choice(np.arange(n), n)
    idx, gg = duplicated(g, pick)
    old = BP.fit(gg, yM[idx], yP[idx])
    new = BP.fit(g, yM, yP, w=np.bincount(pick, minlength=n))
    assert abs(old["lambda"] - new["lambda"]) < 1e-4


def test_unit_weights_are_the_plain_fit():
    g, yM, yP, n = data()
    assert abs(BP.fit(g, yM, yP)["lambda"] - BP.fit(g, yM, yP, w=np.ones(n))["lambda"]) < 1e-10
