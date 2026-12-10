# SciBench (xw27/scibench, 10 college textbooks: physics, chemistry, math, statistics) -> problems.jsonl for
# scripts/replication_modal.py. The unit goes into the prompt, as in SciBench; gold = answer_number.
# Seeded shuffle, so a run stopped by its budget is a random subset. ids start at 20000.
#   python build_problems.py <dir with the 10 json files> <out>
import glob, hashlib, json, os, random, re, sys

src, out = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(src, "*.json"))):
    book = os.path.basename(f)[:-5]
    for k, r in enumerate(json.load(open(f))):
        gold = r["answer_number"].strip().replace(",", "").replace("−", "-")
        unit = re.sub(r"\s+", " ", r["unit"]).strip()
        text = r["problem_text"].strip()
        if unit and unit not in ("$",):
            text += f"\n\nGive the final answer as a number in units of {unit}."
        rows.append({"problem": text, "gold": gold, "unit": unit, "level": book, "subject": book,
                     "uid": f"scibench/{book}/{r['problemid'].strip()}/{k}"})
random.Random(0).shuffle(rows)
for i, r in enumerate(rows):
    r["problem_id"] = str(20000 + i)
with open(out, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(rows), "problems ->", out, "sha256", hashlib.sha256(open(out, "rb").read()).hexdigest())
