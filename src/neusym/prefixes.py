# run_rollouts prefix files from the E1 traces (DeepSeek, sampled ids stored):
#   e2      author at c_p from the sampled ids: problems with >= 2 traces alive at c_p, up to 4 of them, seeded
#   peer    the e2 prefixes decoded and re-tokenized after another model's prompt (E3 with Qwen3's t0; E3b/E3c
#           with DeepSeek's own t0, i.e. self from re-tokenized text). echo check: the ids decode to the text
#   inject  each site's versions (clean, consequential, operand, unused if present), truncated at the end of the
#           site's line; author from ids with one id swapped, peer re-tokenized; identity checks per version
# a cut that splits a UTF-8 character moves back to the last token that ends one, for author and peer alike
# cap: MAX_NEW generated tokens per trace, so a continuation gets MAX_NEW - prefix length (spec.MAX_NEW)
#   python src/neusym/prefixes.py e2 --e1 <sources.jsonl> --t0 <t0.jsonl> --cuts results/neusym/cuts.csv --out e2.jsonl
#   python src/neusym/prefixes.py peer --from e2.jsonl --e1 <sources.jsonl> --t0 <qwen t0.jsonl> --tokenizer Qwen/Qwen3-1.7B --out e3.jsonl
#   python src/neusym/prefixes.py inject --sites sites.jsonl --e1 <sources.jsonl> --t0 <t0.jsonl> [--peer-t0 .. --tokenizer ..] --out inj
import argparse, json, os, random, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sites as SI  # noqa: E402

MAX_NEW, PER_PROBLEM = 32768, 4
THINK_END_IDS = {"deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B": 151649, "Qwen/Qwen3-1.7B": 151668,
                 "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": 128014}
VERSIONS = ("clean", "consequential", "operand", "unused")


def traces(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("round", 0) != 0:
            continue
        for s in r["samples"]:
            ids = s["token_ids"]
            out[f"{r['problem_id']}_{s['sample_idx']}"] = {
                "problem_id": str(r["problem_id"]), "ids": ids[:-1] if ids and ids[-1] in SI.EOS_IDS else ids,
                "text": s["text"], "n_gen": s["n_gen"], "truncated": bool(s["truncated"])}
    return out


def t0s(path):
    return {str(r["problem_id"]): r for r in map(json.loads, open(path))}


def record(t0, prefix_ids, prefix_id, trace_id, cut, source, **extra):
    return {"prefix_id": prefix_id, "source": source, "problem_id": t0["problem_id"], "trace_id": trace_id,
            "checkpoint": f"p{cut}", "cut_token_idx": cut, "gold_answer": t0["gold_answer"],
            "prompt_text": t0["prompt_text"], "prompt_token_ids": t0["prompt_token_ids"],
            "prefix_gen_token_ids": list(prefix_ids), "max_tokens": MAX_NEW - len(prefix_ids),
            "est_cont_tokens": t0.get("est_cont_tokens", 7000), "bos": t0["bos"], "spec_sha256": t0["spec_sha256"],
            **extra}


def alive(t, c, think_end_id=THINK_END_IDS[SI.MODEL]):
    return t["n_gen"] > c and think_end_id not in t["ids"][:c]


def whole_char_cut(ids, c, tok_bytes):
    raw = b"".join(tok_bytes(i) for i in ids[:c])
    while c > 0:
        try:
            raw.decode("utf-8")
            return c
        except UnicodeDecodeError:
            c -= 1
            raw = raw[:len(raw) - len(tok_bytes(ids[c]))]
    return c


def e2(tr, t0, cuts, tok_bytes, seed=0, think_end_id=THINK_END_IDS[SI.MODEL]):
    by = {}
    for tid, t in sorted(tr.items()):
        c = cuts.get(t["problem_id"])
        if c is not None and alive(t, c, think_end_id):
            by.setdefault(t["problem_id"], []).append(tid)
    out = []
    for p in sorted(by, key=int):
        if len(by[p]) < 2:
            continue
        for tid in sorted(random.Random(SI.seed_of(seed, p)).sample(by[p], min(PER_PROBLEM, len(by[p])))):
            c = whole_char_cut(tr[tid]["ids"], cuts[p], tok_bytes)
            out.append(record(t0[p], tr[tid]["ids"][:c], f"e2/{tid}/{cuts[p]}", tid, c, "e2", c_p=cuts[p]))
    return out


class Decoder:
    def __init__(self, tok_bytes):
        self.tok_bytes = tok_bytes

    def __call__(self, ids):
        return b"".join(self.tok_bytes(i) for i in ids).decode("utf-8")


def reencode(tok, text):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return ids, tok.decode(ids, clean_up_tokenization_spaces=False) == text


def peer(rows, t0, tok, decode, tag):
    out, bad = [], 0
    for r in rows:
        text = decode(r["prefix_gen_token_ids"])
        ids, ok = reencode(tok, text)
        bad += not ok
        out.append(record(t0[r["problem_id"]], ids, f"{tag}/{r['prefix_id']}", r["trace_id"], r["cut_token_idx"], tag,
                          author_prefix_tokens=len(r["prefix_gen_token_ids"]), echo_ok=ok))
    return out, bad


def swap(ids, edit):
    out = list(ids)
    out[edit["edit_tok"]] = edit["new_token"]
    return out


def inject(site_rows, tr, t0, decode, peer_t0=None, tok=None):
    author, peer_rows, checks = [], [], []
    for s in site_rows:
        t, k = tr[s["trace_id"]], s["trunc_tok"]
        clean = t["ids"][:k]
        clean_text = decode(clean)
        for v in VERSIONS:
            e = None if v == "clean" else s["sites"].get(v)
            if v != "clean" and e is None:
                continue
            ids = clean if e is None else swap(clean, e)
            text = decode(ids)
            chk = {"site": s["trace_id"], "version": v, "n_ids_changed": sum(a != b for a, b in zip(ids, clean)),
                   "n_chars_changed": sum(a != b for a, b in zip(text, clean_text)), "same_length": len(text) == len(clean_text)}
            if e is not None:
                chk["edited_char_ok"] = text[e["value_char"] + e["digit_index"]] == e["edited_value"][e["digit_index"]]
            pid = f"inj/{s['trace_id']}/{v}"
            author.append(record(t0[t["problem_id"]], ids, pid, s["trace_id"], k, "inject", version=v))
            if tok is not None:
                pids, ok = reencode(tok, text)
                cids, _ = reencode(tok, clean_text)
                chk.update({"peer_echo_ok": ok, "peer_ids_changed": sum(a != b for a, b in zip(pids, cids))
                            + abs(len(pids) - len(cids))})
                peer_rows.append(record(peer_t0[t["problem_id"]], pids, f"peer/{pid}", s["trace_id"], k, "inject_peer",
                                        version=v, author_prefix_tokens=k))
            checks.append(chk)
    return author, peer_rows, checks


def write(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["e2", "peer", "inject"])
    ap.add_argument("--e1", required=True)
    ap.add_argument("--t0", required=True, help="t0 records of the model that continues (author for e2 / inject)")
    ap.add_argument("--cuts")
    ap.add_argument("--from", dest="src")
    ap.add_argument("--sites")
    ap.add_argument("--peer-t0")
    ap.add_argument("--tokenizer", help="HF id of the continuing model's tokenizer (peer, inject with --peer-t0)")
    ap.add_argument("--author-model", default=SI.MODEL, help="the model that wrote the --e1 traces")
    ap.add_argument("--list", default="mixed", help="e2: problem list of cuts.csv (mixed, or stratum for population D)")
    ap.add_argument("--tag", default="e3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tr, t0 = traces(a.e1), t0s(a.t0)
    tok_bytes, _ = SI.tokenizer(a.author_model)
    decode = Decoder(tok_bytes)
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    if a.mode == "e2":
        cuts = pd.read_csv(a.cuts, dtype={"problem_id": str})
        rows = e2(tr, t0, cuts[cuts.list == a.list].set_index("problem_id").c_p.to_dict(), tok_bytes, think_end_id=THINK_END_IDS[a.author_model])
        write(rows, a.out)
        moved = sum(r["cut_token_idx"] != r["c_p"] for r in rows)
        print(f"e2: {len(rows)} prefixes from {len({r['problem_id'] for r in rows})} problems, "
              f"{moved} cuts moved back to a whole character -> {a.out}")
    elif a.mode == "peer":
        rows, bad = peer(list(map(json.loads, open(a.src))), t0, tok, decode, a.tag)
        write(rows, a.out)
        print(f"{a.tag}: {len(rows)} prefixes, echo failures {bad} -> {a.out}")
    else:
        sites = list(map(json.loads, open(a.sites)))
        author, peer_rows, checks = inject(sites, tr, t0, decode, t0s(a.peer_t0) if a.peer_t0 else None, tok)
        write(author, f"{a.out}/inject_author.jsonl")
        if peer_rows:
            write(peer_rows, f"{a.out}/inject_peer.jsonl")
        write(checks, f"{a.out}/inject_checks.jsonl")
        c = pd.DataFrame(checks)
        edited = c[c.version != "clean"]
        ok = (edited.n_ids_changed == 1).all() and (edited.n_chars_changed == 1).all() and edited.same_length.all() \
            and edited.edited_char_ok.all() and (c[c.version == "clean"].n_ids_changed == 0).all()
        if "peer_echo_ok" in c:
            ok = ok and c.peer_echo_ok.all() and (edited.peer_ids_changed == 1).all()
        print(c.groupby("version").size().to_dict(), "identity checks", "PASS" if ok else "FAIL")
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
