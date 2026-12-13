# are the author's injection prefixes (sampled ids, one id swapped) the tokenizer's canonical encoding of their text?
# if so, author-from-ids and author-from-text are the same input and token form cannot explain an author effect
#   python src/neusym/ids_canonical.py results/neusym/runs/inject_author.jsonl.gz > results/neusym/ids_canonical.json
import gzip, json, sys
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
rows, bad = 0, []
for l in gzip.open(sys.argv[1], "rt"):
    r = json.loads(l)
    if r["version"] not in ("clean", "consequential"):
        continue
    rows += 1
    ids = r["prefix_gen_token_ids"]
    if t(t.decode(ids, clean_up_tokenization_spaces=False), add_special_tokens=False)["input_ids"] != ids:
        bad.append(r["prefix_id"])
print(json.dumps({"prefixes": rows, "canonical": rows - len(bad), "not_canonical": bad,
                  "sites_affected": sorted({p.split("/")[-2] for p in bad})}, indent=1))
