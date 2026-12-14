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


def test_companions_run_and_stay_in_range():
    r = PO.companions(world(True))
    for v in r.values():
        assert 0 <= v["acc"] <= 1 and v["cost"] > 0


def test_crossed_A_is_zero_when_authorship_does_not_matter():
    import harm as H
    import secondaries as S
    rng = np.random.default_rng(4)
    da = H.simulate(rng, 200, 2, 12, {"M": 2.0, "P": 2.5}, {"M": 0.8, "P": 0.5}, {"M": 1.0, "P": 1.0})
    db = H.simulate(rng, 200, 2, 12, {"M": 2.5, "P": 2.0}, {"M": 0.5, "P": 0.8}, {"M": 1.0, "P": 1.0})
    r = S.crossed(da, db, (12, 12), (12, 12), B=100)
    assert r["A_ci"][0] < 0 < r["A_ci"][1] and r["model_effect_ci"][0] > 0


def test_holm_missing_enters_with_p_one(tmp_path):
    import argparse, json
    import secondaries as S
    (tmp_path / "h2.json").write_text(json.dumps({"H2b": {"p_one_sided": 0.001}}))
    r = S.holm(argparse.Namespace(h2=str(tmp_path / "h2.json"), h2x=None, s4=None, audit=None, s6=None))
    assert r["H2b"]["rejected"] and r["S4"]["p"] == 1.0 and not r["S4"]["rejected"]


def test_h2_ids_pool_topups_and_skip_unused(tmp_path):
    import json
    import h2 as H2
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("".join(json.dumps(r) + "\n" for r in [
        {"prefix_id": "inj/1_0/clean", "samples": [{"correct": True}] * 6},
        {"prefix_id": "inj/1_0/unused", "samples": [{"correct": True}] * 6}]))
    b.write_text(json.dumps({"prefix_id": "inj2/1_0/clean", "samples": [{"correct": False}] * 6}) + "\n")
    S, k = H2.successes(f"{a},{b}")
    assert k == 12 and S == {("1_0", "clean"): 6}
