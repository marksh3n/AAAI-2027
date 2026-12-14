# prefix files for the contamination check (Amendment 7): one record per problem with an empty prefix, so the forced
# reader (readers.py forced) answers with no thinking at all. DeepSeek on all 368 E1 problems (prompts from e2 and
# e2_stratum), Qwen3 on the 168 mixed problems (prompts from e3).
#   python src/neusym/nothink.py --from results/neusym/runs/e2.jsonl,results/neusym/runs/e2_stratum.jsonl --out nothink_ds.jsonl
import argparse, json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seen = {}
    for path in a.src.split(","):
        for r in map(json.loads, open(path)):
            q = str(r["problem_id"])
            if q not in seen:
                seen[q] = {"prefix_id": f"nothink/{q}", "problem_id": q, "trace_id": None, "cut_token_idx": 0,
                           "gold_answer": r["gold_answer"], "prompt_token_ids": r["prompt_token_ids"],
                           "prefix_gen_token_ids": [], "version": "nothink"}
    with open(a.out, "w") as f:
        for q in sorted(seen, key=int):
            f.write(json.dumps(seen[q]) + "\n")
    print(f"{len(seen)} problems -> {a.out}")


if __name__ == "__main__":
    main()
