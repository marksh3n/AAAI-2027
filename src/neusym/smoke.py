# smoke prefix files on MATH-500 DeepSeek traces (data/hf/traces_B.jsonl; text re-tokenized, never confirmatory
# problems): G-T = 20 prefixes at 2,048 tokens for author and peer; G-I smoke = 10 injection sites x versions.
# writes problems.jsonl for gpu_prep t0; run t0 for each model, then build:
#   python src/neusym/smoke.py problems --traces data/hf/traces_B.jsonl --out smoke
#   E0_MODEL=qwen3-1.7b python src/replication/gpu_prep.py t0 --problems smoke/problems.jsonl --out smoke/t0_qwen3.jsonl
#   python src/replication/gpu_prep.py t0 --problems smoke/problems.jsonl --out smoke/t0_deepseek.jsonl
#   python src/neusym/smoke.py build --traces data/hf/traces_B.jsonl --out smoke
import argparse, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prefixes as PF  # noqa: E402
import sites as SI  # noqa: E402

CUT, N_TRANSPLANT, N_SITES, SEED = 2048, 20, 10, 0


def load(path, tok):
    out = {}
    for r in map(json.loads, open(path)):
        ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        if tok.decode(ids) == r["text"]:
            out[r["trace_id"]] = {**r, "problem_id": str(r["problem_id"]), "ids": ids, "token_ids": ids,
                                  "truncated": bool(r["trunc"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["problems", "build"])
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.stage == "problems":
        seen = {}
        for r in map(json.loads, open(a.traces)):
            seen.setdefault(str(r["problem_id"]), {"problem_id": str(r["problem_id"]), "problem": r["problem"],
                                                   "gold": r["gold"], "level": r["level"], "subject": r["subject"],
                                                   "uid": r["uid"]})
        PF.write(list(seen.values()), f"{a.out}/problems.jsonl")
        return
    from transformers import AutoTokenizer
    tr = load(a.traces, AutoTokenizer.from_pretrained(SI.MODEL))
    ta, tp = PF.t0s(f"{a.out}/t0_deepseek.jsonl"), PF.t0s(f"{a.out}/t0_qwen3.jsonl")
    tok_bytes, digits = SI.tokenizer()
    decode = PF.Decoder(tok_bytes)
    alive = sorted(k for k, t in tr.items() if PF.alive(t, CUT))
    pick = random.Random(SEED).sample(alive, N_TRANSPLANT)
    author = [PF.record(ta[tr[k]["problem_id"]], tr[k]["ids"][:CUT], f"smoke/{k}/{CUT}", k, CUT, "smoke")
              for k in sorted(pick)]
    peer, bad = PF.peer(author, tp, AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B"), decode, "smoke_peer")
    PF.write(author, f"{a.out}/transplant_author.jsonl")
    PF.write(peer, f"{a.out}/transplant_peer.jsonl")
    lens = {}
    for t in tr.values():
        lens.setdefault(t["problem_id"], []).append(t["n_gen"])
    cuts = {p: SI_cut(v) for p, v in lens.items()}
    sites, _ = SI.select(list(tr.values()), cuts, tok_bytes, digits, SI.defaults())
    sites = [s for s in sites if s["sites"]["operand"]]
    sites = random.Random(SEED).sample(sites, N_SITES)
    ia, ip, checks = PF.inject(sites, {k: {**t, "ids": t["ids"]} for k, t in tr.items()}, ta, decode, tp,
                               AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B"))
    PF.write(ia, f"{a.out}/inject_author.jsonl")
    PF.write(ip, f"{a.out}/inject_peer.jsonl")
    PF.write(checks, f"{a.out}/inject_checks.jsonl")
    print(f"transplant: {len(author)} prefixes, peer echo failures {bad}; inject: {len(ia)} author, {len(ip)} peer rows")


def SI_cut(lengths):
    import cuts as C
    import numpy as np
    return C.cut_of(float(np.median(lengths)), 0.5)


if __name__ == "__main__":
    main()
