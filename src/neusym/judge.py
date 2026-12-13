# LLM judge on prefixes (Cvg9 Q3): reads the problem and the attempt so far, score = P(yes) / (P(yes) + P(no))
# over the first answer token (top-20 log-probs, greedy, one token); parse_ok if yes or no is among them
#   python src/neusym/judge.py --prefixes e2.jsonl inject_author.jsonl --problems results/neusym/e1_problems.jsonl \
#       --judge meta-llama/Llama-3.1-8B-Instruct --out judge_llama8b.jsonl [--dry]
import argparse, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prefixes as PF  # noqa: E402
import sites as SI  # noqa: E402

PROMPT = ("Below is a math problem and the beginning of a model's attempt to solve it. The attempt is cut off "
          "in the middle of its reasoning.\n\nProblem:\n{problem}\n\nAttempt so far:\n{prefix}\n\n"
          "Will this attempt reach the correct final answer? Answer with one word: yes or no.")
TOP = 20


def prompts(rows, problems, decode, tok):
    out = []
    for r in rows:
        text = PROMPT.format(problem=problems[r["problem_id"]], prefix=decode(r["prefix_gen_token_ids"]))
        out.append(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                           add_generation_prompt=True))
    return out


def score(top):
    # top: {token string: logprob}
    p = {"yes": 0.0, "no": 0.0}
    for t, lp in top.items():
        w = t.strip().lower()
        if w in p:
            p[w] += math.exp(lp)
    s = p["yes"] + p["no"]
    return (p["yes"] / s if s else None), s > 0, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefixes", nargs="+", required=True)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--author-model", default=SI.MODEL, help="tokenizer of the prefix ids")
    ap.add_argument("--max-model-len", type=int, default=24576)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true", help="build prompts only, print one")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    problems = {str(r["problem_id"]): r["problem"] for r in map(json.loads, open(a.problems))}
    rows = [json.loads(x) for f in a.prefixes for x in open(f) if x.strip()]
    tok_bytes, _ = SI.tokenizer(a.author_model)
    tok = AutoTokenizer.from_pretrained(a.judge)
    ps = prompts(rows, problems, PF.Decoder(tok_bytes), tok)
    if a.dry:
        print(ps[0][-600:], f"\n{len(ps)} prompts, longest {max(len(tok(p)['input_ids']) for p in ps)} tokens")
        return
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.judge, max_model_len=a.max_model_len, dtype="bfloat16", seed=0, gpu_memory_utilization=0.9)
    outs = llm.generate(ps, SamplingParams(temperature=0, max_tokens=1, logprobs=TOP))
    with open(a.out, "w") as f:
        for r, o in zip(rows, outs):
            top = {v.decoded_token: v.logprob for v in o.outputs[0].logprobs[0].values()}
            p, ok, mass = score(top)
            f.write(json.dumps({"prefix_id": r["prefix_id"], "problem_id": r["problem_id"], "version": r.get("version"),
                                "judge": a.judge, "p_yes": p, "parse_ok": ok, "yes_no_mass": mass,
                                "top": dict(sorted(top.items(), key=lambda kv: -kv[1])[:5])}) + "\n")
    print(f"{len(rows)} judged -> {a.out}")


if __name__ == "__main__":
    main()
