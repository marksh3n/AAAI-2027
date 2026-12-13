# fate of an injected value in one continuation (slip_scan's number matching, every written form of a value):
#   consequential  first of d (true) or d' (written) in the continuation decides:
#                  repaired (d first; "recomputed" if a claim with the site's left side evaluates to d),
#                  propagated (d' first), bypassed (neither)
#   clean, operand reused (d written) or not; operand also records whether the false claim's value a op b' is
#                  written before d (the model followed the edited operand)
#   unclassifiable d or d' written in the problem statement
#   python src/neusym/fate.py --sites sites.jsonl --prefixes inject_author.jsonl --out-file <run_rollouts out> --out fate.csv
import argparse, json, os, sys
from fractions import Fraction

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "injection"))
from slip_scan import find_claims, normalize, spans  # noqa: E402


def first(text, value):
    s = spans(text, Fraction(value), 0, len(text))
    return min(a for a, _ in s) if s else None


def label(cont, version, d, d_new, lhs, problem, operand_value=None):
    if first(problem, d) is not None or (d_new and first(problem, d_new) is not None):
        return {"fate": "unclassifiable"}
    at_d = first(cont, d)
    if version != "consequential":
        out = {"fate": "reused" if at_d is not None else "not reused"}
        if version == "operand" and operand_value is not None:
            at_o = first(cont, operand_value)
            out["followed_operand"] = at_o is not None and (at_d is None or at_o < at_d)
        return out
    at_n = first(cont, d_new)
    if at_d is None and at_n is None:
        return {"fate": "bypassed"}
    if at_n is not None and (at_d is None or at_n < at_d):
        return {"fate": "propagated", "later_repaired": at_d is not None}
    recomputed = any(c["status"] == "ok" and c["lhs"] == normalize(lhs) and c["true"] == Fraction(d)
                     for c in find_claims(cont))
    return {"fate": "repaired", "recomputed": recomputed}


def run(sites, prefixes, rows):
    site = {s["trace_id"]: s for s in sites}
    pre = {p["prefix_id"]: p for p in prefixes}
    out = []
    for r in rows:
        p = pre[r["prefix_id"].split("#")[0]]
        s = site[p["trace_id"]]
        cs, op = s["sites"]["consequential"], s["sites"].get("operand")
        lhs = cs["statement"].split("=")[0]
        problem = p["prompt_text"]
        for smp in r["samples"]:
            f = label(smp["text"], p["version"], cs["value"], cs["edited_value"], lhs, problem,
                      op["claim_value_after"] if op and p["version"] == "operand" else None)
            out.append({"trace_id": p["trace_id"], "version": p["version"], "sample_idx": smp["sample_idx"],
                        "correct": bool(smp["correct"]), **f})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    for k in ("sites", "prefixes", "out-file", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    load = lambda p: [json.loads(x) for x in open(p) if x.strip()]
    df = run(load(a.sites), load(a.prefixes), load(a.out_file))
    df.to_csv(a.out, index=False)
    print(df.groupby(["version", "fate"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
