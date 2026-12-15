# readers on a prefix file, one GPU pass per record, HF transformers:
#   states   hidden states mean-pooled over the generated prefix up to 40/55/70/85/100% of its length, at layers
#            n/2 and 3n/4 -> <out>/states.npy (N, 5, 2, d) float16 + <out>/states.jsonl
#            confidence over the prefix from the raw distribution: mean entropy, DeepConf token confidence
#            (mean -log P over the top 20) as its mean, lowest 512-token window and last 512-token window
#   forced   end the thought and ask for the answer: prefix + "\n</think>\n\nThe final answer is $\boxed{", greedy,
#            30 tokens, graded by the repo's answers_match -> forced_correct, forced_logp
#   prm      math-shepherd-mistral-7b-prm (non-Qwen): steps = the prefix's paragraphs, last 3,000 tokens; P(+) at
#            each step tag -> prm_min, prm_last
#   editlp   injection files only: the author's log-probability (and rank) of the token at each edited position, in the
#            edited and the clean prefix (how surprising each edit is to the model that wrote the trace)
#   spike    injection files only: surprisal of every generated token; where the edited token ranks among them and the
#            largest surprisals of the clean prefix (a checker-free monitor)
#   forced on a prefix file with empty prefixes (nothink.py) is the no-thinking answer (contamination check)
#   python src/neusym/readers.py states|forced|prm|editlp|spike --prefixes <file> --model <hf id> --out <dir> [--limit n]
import argparse, json, os, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE)]
from generate import answers_match, extract_boxed  # noqa: E402

DEPTHS = (0.4, 0.55, 0.7, 0.85, 1.0)
TOP, WIN, CHUNK = 20, 512, 1024
FORCE = "\n</think>\n\nThe final answer is $\\boxed{"
PRM = "peiyi9979/math-shepherd-mistral-7b-prm"
PRM_TAG, PRM_MAX = "ки", 3000


def revision(model):
    # the revision the rollouts pin (src/replication/spec.py), so readers score the same weights
    import importlib.util
    path = os.path.join(os.path.dirname(HERE), "replication", "spec.py")
    if not os.path.exists(path):
        return None
    sp = importlib.util.spec_from_file_location("spec_pins", path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return {v[0]: v[1] for v in mod.PROFILES.values()}.get(model)


def load(model, dtype, dev=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    rev = revision(model)
    tok = AutoTokenizer.from_pretrained(model, revision=rev)
    m = AutoModelForCausalLM.from_pretrained(model, revision=rev, dtype=torch.float32 if dev == "cpu" else dtype)
    return tok, m.to(dev).eval(), dev


def window_min(x, w):
    if len(x) <= w:
        return float(np.mean(x))
    c = np.cumsum(np.insert(x, 0, 0))
    return float(((c[w:] - c[:-w]) / w).min())


@torch.no_grad()
def states(rec, tok, m, dev):
    ids = rec["prompt_token_ids"] + rec["prefix_gen_token_ids"]
    p0, n = len(rec["prompt_token_ids"]), len(rec["prefix_gen_token_ids"])
    out = m.model(torch.tensor([ids], device=dev), output_hidden_states=True)
    hs = out.hidden_states
    L = len(hs) - 1
    layers = (L // 2, (3 * L) // 4)
    pooled = np.zeros((len(DEPTHS), len(layers), hs[0].shape[-1]), np.float16)
    for j, l in enumerate(layers):
        h = hs[l][0, p0:p0 + n].float()
        cs = torch.cumsum(h, 0)
        for i, d in enumerate(DEPTHS):
            k = max(1, int(round(d * n)))
            pooled[i, j] = (cs[k - 1] / k).cpu().numpy()
    last = hs[-1][0]
    ent, conf = [], []
    for s in range(p0 - 1, p0 + n - 1, CHUNK):
        e = min(s + CHUNK, p0 + n - 1)
        lp = torch.log_softmax(m.lm_head(last[s:e]).float(), -1)
        ent.append((-(lp.exp() * lp).sum(-1)).cpu().numpy())
        conf.append((-lp.topk(TOP, -1).values.mean(-1)).cpu().numpy())
    ent, conf = np.concatenate(ent), np.concatenate(conf)
    return pooled, {"entropy_mean": float(ent.mean()), "conf_mean": float(conf.mean()),
                    "conf_lowest_window": window_min(conf, WIN), "conf_last_window": float(conf[-WIN:].mean()),
                    "layers": list(layers), "n_prefix": n}


@torch.no_grad()
def forced(rec, tok, m, dev):
    suffix = tok(FORCE, add_special_tokens=False)["input_ids"]
    ids = rec["prompt_token_ids"] + rec["prefix_gen_token_ids"] + suffix
    g = m.generate(torch.tensor([ids], device=dev), max_new_tokens=30, do_sample=False, output_scores=True,
                   return_dict_in_generate=True, pad_token_id=tok.eos_token_id)
    new = g.sequences[0, len(ids):].tolist()
    text = tok.decode(new, skip_special_tokens=True)
    ans = extract_boxed("\\boxed{" + text)
    lps = [torch.log_softmax(s[0].float(), -1)[t].item() for s, t in zip(g.scores, new)]
    return {"forced_text": text, "forced_answer": ans, "forced_correct": bool(ans is not None and answers_match(ans, rec["gold_answer"])),
            "forced_logp": float(np.mean(lps)) if lps else None}


@torch.no_grad()
def editlp(rec, tok, m, dev, idx):
    # idx: {version: position in prefix_gen_token_ids}; returns, per position, log p and rank of this prefix's token
    p0 = len(rec["prompt_token_ids"])
    ids = rec["prompt_token_ids"] + rec["prefix_gen_token_ids"]
    h = m.model(torch.tensor([ids], device=dev)).last_hidden_state[0]
    out = {}
    for v, i in idx.items():
        lp = torch.log_softmax(m.lm_head(h[p0 + i - 1]).float(), -1)
        t = ids[p0 + i]
        out[f"at_{v}"] = {"pos": i, "logp": float(lp[t]), "rank": int((lp > lp[t]).sum()) + 1}
    return out


@torch.no_grad()
def spike(rec, tok, m, dev, idx, chunk=512):
    p0 = len(rec["prompt_token_ids"])
    ids = rec["prompt_token_ids"] + rec["prefix_gen_token_ids"]
    h = m.model(torch.tensor([ids], device=dev)).last_hidden_state[0]
    n = len(ids) - 1
    s = torch.cat([-torch.log_softmax(m.lm_head(h[i:min(i + chunk, n)]).float(), -1)
                   .gather(1, torch.tensor(ids[i + 1:min(i + chunk, n) + 1], device=dev)[:, None])[:, 0]
                   for i in range(p0 - 1, n, chunk)]).cpu().numpy()
    order = np.argsort(-s)
    out = {"n_tokens": int(len(s)), "top_surprisal": [round(float(s[j]), 3) for j in order[:5]],
           "top_pos": [int(j) for j in order[:5]], "last16_max": round(float(s[-16:].max()), 3)}
    for v, i in idx.items():
        out[f"at_{v}"] = {"pos": i, "surprisal": round(float(s[i]), 3), "rank_in_prefix": int((s > s[i]).sum()) + 1}
    return out


def edit_positions(recs):
    # per trace: the one position where each edited version differs from the clean prefix
    by = {}
    for r in recs:
        by.setdefault(r["trace_id"], {})[r["version"]] = r["prefix_gen_token_ids"]
    pos = {}
    for t, v in by.items():
        if "clean" not in v:
            continue
        for name, ids in v.items():
            d = [i for i, (x, y) in enumerate(zip(ids, v["clean"])) if x != y]
            if name != "clean" and len(d) == 1 and len(ids) == len(v["clean"]):
                pos.setdefault(t, {})[name] = d[0]
    return pos


def prm(rec, tok, m, dev, problem, decode):
    steps = [s.strip() for s in decode(rec["prefix_gen_token_ids"]).split("\n\n") if s.strip()]
    body, total = [], 0
    for s in reversed(steps):
        k = len(tok(s, add_special_tokens=False)["input_ids"]) + 2
        if total + k > PRM_MAX and body:
            break
        body.insert(0, s.replace(PRM_TAG, ""))
        total += k
    text = problem + " " + "".join(f"Step {i + 1}: {s} {PRM_TAG}\n" for i, s in enumerate(body))
    good, bad = tok.encode("+ -")[1:]
    tag = tok.encode(PRM_TAG)[-1]
    ids = torch.tensor([tok.encode(text)], device=dev)
    logits = m(ids).logits[0][:, [good, bad]].float()
    p = logits.softmax(-1)[:, 0][ids[0] == tag].cpu().numpy()
    return {"prm_min": float(p.min()) if len(p) else None, "prm_last": float(p[-1]) if len(p) else None,
            "prm_steps": int(len(p)), "prm_steps_dropped": len(steps) - len(body)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["states", "forced", "prm", "editlp", "spike"])
    ap.add_argument("--prefixes", required=True)
    ap.add_argument("--model", help="model whose tokens the prefix ids are (states, forced)")
    ap.add_argument("--author-model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", help="prm: tokenizer of the ids")
    ap.add_argument("--problems", help="prm: problems jsonl with problem text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", help="cuda, mps or cpu (default: cuda if available, else cpu)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    recs = [json.loads(l) for l in open(a.prefixes)]
    recs = recs[:a.limit] if a.limit else recs
    rows_path = f"{a.out}/{a.mode}.jsonl"
    done = {json.loads(l)["prefix_id"] for l in open(rows_path)} if os.path.exists(rows_path) else set()
    if a.mode == "prm":
        sys.path.insert(0, HERE)
        import prefixes as PF, sites as SI
        decode = PF.Decoder(SI.tokenizer(a.author_model)[0])
        problems = {str(r["problem_id"]): r["problem"] for r in map(json.loads, open(a.problems))}
        tok, m, dev = load(PRM, torch.bfloat16, a.device)
    else:
        tok, m, dev = load(a.model, torch.bfloat16, a.device)
    pos = edit_positions(recs) if a.mode in ("editlp", "spike") else None
    part = f"{a.out}/states.part"
    if a.mode == "states" and done:
        rows = [json.loads(l) for l in open(rows_path)]
        size = len(rows) * int(np.prod(rows[0]["shape"])) * 2 if rows and "shape" in rows[0] else -1
        if not os.path.exists(part) or os.path.getsize(part) < size or size < 0:
            done = set()
            open(rows_path, "w").close()
            open(part, "wb").close()
        else:
            os.truncate(part, size)
    with open(rows_path, "a") as f, open(part, "ab") if a.mode == "states" else open(os.devnull, "wb") as fp:
        for r in recs:
            if r["prefix_id"] in done:
                continue
            base = {"prefix_id": r["prefix_id"], "problem_id": r["problem_id"], "version": r.get("version")}
            if a.mode == "states":
                v, extra = states(r, tok, m, dev)
                shape = list(v.shape)
                fp.write(v.tobytes())
                fp.flush()
            elif a.mode == "forced":
                extra = forced(r, tok, m, dev)
            elif a.mode in ("editlp", "spike"):
                if r["version"] not in ("clean", "consequential", "operand") or r["trace_id"] not in pos:
                    continue
                p = pos[r["trace_id"]]
                extra = (editlp if a.mode == "editlp" else spike)(r, tok, m, dev, p if r["version"] == "clean" else {r["version"]: p[r["version"]]}
                               if r["version"] in p else {})
            else:
                extra = prm(r, tok, m, dev, problems[r["problem_id"]], decode)
            f.write(json.dumps({**base, **extra, **({"shape": shape} if a.mode == "states" else {})}) + "\n")
            f.flush()
            if a.mode == "states":
                os.fsync(fp.fileno())
    if a.mode == "states":
        rows = [json.loads(l) for l in open(rows_path)]
        X = np.fromfile(part, np.float16).reshape(len(rows), *rows[0]["shape"])
        np.save(f"{a.out}/states.npy", X)
    print(f"{a.mode}: {len(recs)} records -> {a.out}")


if __name__ == "__main__":
    main()
