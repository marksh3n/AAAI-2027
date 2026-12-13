# H2 injection sites from finished DeepSeek traces with stored sampled ids. inject.candidates' rules, unchanged:
#   consequential: verified "a op b = d" in <think>, d an integer of >= 2 digits, written later and nowhere before,
#                  first reuse within --horizon tokens of the edit, edit token in [min_tok, max_tok]
#   benign:        d written nowhere else in the trace
# then: truncate at the end of the consequential claim's line, which must end before c_p, with no reuse of d
# before that point; per trace keep the last such site; at most --per-problem traces per problem, seeded.
# controls on the same prefix:
#   operand: one digit of the last integer operand of the same claim changed so the claim is false while d,
#            the value the trace reuses, stays right (non-leading digit if it has >= 2 digits)
#   unused:  nearest earlier benign site, same digit count, within --max-gap tokens (inject.pair_up); rare
# token positions are the stored ids, the edit swaps one digit id; inject.py's drift filter is not needed.
#   python src/neusym/sites.py --sources <sources.jsonl> --cuts results/neusym/cuts.csv --out <dir>
import argparse, json, os, random, re, sys
from collections import Counter
from types import SimpleNamespace

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "injection"))
from inject import candidates, pair_up, seed_of  # noqa: E402
from slip_scan import MAX_NEW, MODEL, THINK_END, evaluate, find_claims, fmt, normalize, tag_context  # noqa: E402

THINK_END_ID, EOS_IDS = 151649, (151643, 151645)
EOS_OF = {"deepseek-ai/DeepSeek-R1-Distill-Llama-8B": (128001,)}
INT = re.compile(r"(?<![\d.])\d+(?![\d.])")


class Ids:
    # stored ids of one trace, their char offsets in its text, and the one-digit-swap encoder for candidates()
    def __init__(self, ids, text, tok_bytes, digit_ids, eos_ids=EOS_IDS):
        ids = ids[:-1] if ids and ids[-1] in eos_ids else ids
        bs = [tok_bytes(i) for i in ids]
        raw = text.encode("utf-8")
        if b"".join(bs) != raw:
            raise ValueError("ids do not decode to the text")
        char_at = [0] * (len(raw) + 1)
        k = 0
        for c, ch in enumerate(text):
            for _ in range(len(ch.encode("utf-8"))):
                char_at[k] = c
                k += 1
        char_at[len(raw)] = len(text)
        offs, b = [], 0
        for x in bs:
            offs.append((char_at[b], char_at[b + len(x)]))
            b += len(x)
        self.ids, self.offsets, self.text, self.digit_ids = list(ids), offs, text, digit_ids

    def encode(self, edited):
        diff = [i for i, (x, y) in enumerate(zip(self.text, edited)) if x != y]
        if len(edited) != len(self.text) or len(diff) != 1 or not edited[diff[0]].isdigit():
            return [], []
        j = next((k for k, (lo, hi) in enumerate(self.offsets) if lo <= diff[0] < hi), None)
        if j is None:
            return [], []
        lo, hi = self.offsets[j]
        # one token for the digit, or (Llama, Phi: digits grouped in threes) for the digit group holding it
        if not self.text[lo:hi].isdigit() or edited[lo:hi] not in self.digit_ids:
            return [], []
        out = list(self.ids)
        out[j] = self.digit_ids[edited[lo:hi]]
        return out, self.offsets


def byte_decoder():
    # inverse of the byte-level BPE alphabet (GPT-2's bytes_to_unicode)
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def tokenizer(model=MODEL):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    dec = byte_decoder()
    added = {v: k for k, v in tok.get_added_vocab().items()}
    vocab = tok.convert_ids_to_tokens
    tok_bytes = lambda i: added[i].encode() if i in added else bytes(dec[c] for c in vocab(i))
    digits = {}
    for i in range(len(tok)):
        try:
            b = tok_bytes(i).decode()
        except (UnicodeDecodeError, KeyError):
            continue
        if b.isascii() and b.isdigit():
            digits.setdefault(b, i)
    return tok_bytes, digits


def line_end_tok(x, char):
    # index of the token that holds the newline closing the line of char (one past the last token if none)
    nl = x.text.find("\n", char)
    if nl < 0:
        return None
    return next(k for k, (lo, hi) in enumerate(x.offsets) if lo <= nl < hi)


def operand_edit(t, x, site, a):
    text, s0 = t["text"], site["char_offset"]
    eq = s0 + site["statement"].index("=")
    for m in reversed(list(INT.finditer(text, s0, eq))):
        lit, rng = m.group(), random.Random(seed_of(a.seed, t["trace_id"], m.start()))
        i = rng.randrange(1, len(lit)) if len(lit) > 1 else 0
        new = lit[:i] + rng.choice([d for d in "0123456789" if d != lit[i] and (i or d != "0")]) + lit[i + 1:]
        lhs = text[s0:m.start()] + new + text[m.end():eq]
        try:
            v = evaluate(normalize(lhs))
        except Exception:
            continue
        if v == int(site["value"]):
            continue
        ids, _ = x.encode(text[:m.start()] + new + text[m.end():])
        diff = [k for k, (p, q) in enumerate(zip(ids, x.ids)) if p != q]
        if len(diff) != 1 or diff[0] < a.min_tok:
            continue
        return {"value": lit, "edited_value": new, "digit_index": i, "value_char": m.start(), "edit_tok": diff[0],
                "new_token": ids[diff[0]], "claim_value_after": fmt(v)}
    return None


def trace_site(t, x, c_p, a):
    claims = find_claims(t["text"][:t["text"].index(THINK_END)])
    tag_context(claims)
    claims = [{**c, "char_offset": c["start"], "value_end_char": c["end"] - 1,
               "true_value": fmt(c["true"]) if "true" in c else None, "context": c.get("context")} for c in claims]
    cands, why = candidates(t, claims, x.ids, x.offsets, x.encode, a)
    cons = []
    for c in (c for c in cands if c["kind"] == "consequential"):
        end = line_end_tok(x, c["value_char"] + len(c["value"]))
        if end is None or end + 1 > c_p:
            why["line ends at or after c_p"] += 1
        elif c["reuse_toks"][0] <= end:
            why["value reused on its own line"] += 1
        else:
            cons.append({**c, "trunc_tok": end + 1})
    if not cons:
        return None, why
    site = max(cons, key=lambda c: c["edit_tok"])
    ben = [c for c in cands if c["kind"] == "benign" and c["edit_tok"] < site["edit_tok"]]
    p = pair_up([site] + ben, a.max_gap, 1)
    return {"consequential": site, "operand": operand_edit(t, x, site, a),
            "unused": p[0]["benign"] if p else None}, why


def select(traces, cuts, tok_bytes, digit_ids, a, eos_ids=EOS_IDS):
    why, excluded, by_problem = Counter(), Counter(), {}
    for t in traces:
        c_p = cuts.get(t["problem_id"])
        if c_p is None:
            continue
        if t["truncated"] or t["n_gen"] >= MAX_NEW or THINK_END not in t["text"]:
            excluded["truncated or no </think>"] += 1
            continue
        try:
            x = Ids(t["token_ids"], t["text"], tok_bytes, digit_ids, eos_ids)
        except ValueError:
            excluded["ids do not decode to the text"] += 1
            continue
        s, w = trace_site(t, x, c_p, a)
        why.update(w)
        if s:
            by_problem.setdefault(t["problem_id"], []).append({"trace_id": t["trace_id"], "problem_id": t["problem_id"],
                                                                "trace_label": "correct" if t["is_correct"] else "wrong",
                                                                "c_p": c_p, "trunc_tok": s["consequential"]["trunc_tok"],
                                                                "sites": s})
    out = []
    for p in sorted(by_problem, key=int):
        rows = sorted(by_problem[p], key=lambda r: r["trace_id"])
        out += random.Random(seed_of(a.seed, p)).sample(rows, min(a.per_problem, len(rows)))
    stats = {"excluded": dict(excluded), "skipped": dict(why.most_common()),
             "traces_with_a_site": sum(map(len, by_problem.values())), "sites": len(out),
             "with_operand_control": sum(r["sites"]["operand"] is not None for r in out),
             "with_unused_partner": sum(r["sites"]["unused"] is not None for r in out),
             "problems": len({r["problem_id"] for r in out})}
    return out, stats


def traces_of(path, problems):
    for line in open(path):
        r = json.loads(line)
        if r.get("round", 0) != 0 or str(r["problem_id"]) not in problems:
            continue
        for s in r["samples"]:
            yield {"trace_id": f"{r['problem_id']}_{s['sample_idx']}", "problem_id": str(r["problem_id"]),
                   "text": s["text"], "token_ids": s["token_ids"], "n_gen": s["n_gen"],
                   "truncated": bool(s["truncated"]), "is_correct": bool(s["correct"])}


def defaults(**kw):
    a = dict(seed=0, min_digits=2, min_tok=128, max_tok=16384, max_gap=2048, horizon=256, per_problem=2)
    return SimpleNamespace(**{**a, **kw})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", required=True)
    ap.add_argument("--cuts", required=True, help="cuts.csv from cuts.py")
    ap.add_argument("--lists", default="mixed,stratum")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL, help="tokenizer of the model that wrote the sources")
    for k, v in vars(defaults()).items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=int, default=v)
    a = ap.parse_args()
    cuts = pd.read_csv(a.cuts, dtype={"problem_id": str})
    cuts = cuts[cuts.list.isin(a.lists.split(","))].set_index("problem_id").c_p.to_dict()
    tok_bytes, digit_ids = tokenizer(a.model)
    out, stats = select(traces_of(a.sources, set(cuts)), cuts, tok_bytes, digit_ids, a, EOS_OF.get(a.model, EOS_IDS))
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/sites.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    json.dump({**stats, "args": {k: v for k, v in vars(a).items()}}, open(f"{a.out}/sites_summary.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
