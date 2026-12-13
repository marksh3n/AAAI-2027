# problem files for the H2 generalization panel (problem_id, problem, gold; ids disjoint from MATH and SciBench)
#   gsm8k:    openai/gsm8k test, 500 drawn with seed 0, gold = the integer after ####          ids 30000+
#   olympiad: Hothan/OlympiadBench OE_TO_maths_en_COMP, single final answer that is a number,
#             no image, all of them                                                           ids 40000+
#   scibench: results/scibench/problems.jsonl as written on Dec 10 (580, ids 20000+), unchanged
#   python src/neusym/panel_problems.py results/neusym/panel
import hashlib, json, random, re, sys

from datasets import load_dataset

out = sys.argv[1]
NUM = re.compile(r"^-?\d+(\.\d+)?$")


def write(name, rows):
    p = f"{out}/{name}_problems.jsonl"
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(name, len(rows), hashlib.sha256(open(p, "rb").read()).hexdigest()[:16])


g = list(load_dataset("openai/gsm8k", "main", split="test"))
pick = sorted(random.Random(0).sample(range(len(g)), 500))
write("gsm8k", [{"problem_id": str(30000 + i), "problem": g[i]["question"],
                 "gold": g[i]["answer"].split("####")[-1].strip().replace(",", ""), "uid": f"gsm8k/test/{i}"}
                for i in pick])

o = load_dataset("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", split="train")
rows = []
for r in o:
    fa = r["final_answer"] or []
    a = fa[0].strip().strip("$").replace(",", "").replace("\\!", "") if len(fa) == 1 else ""
    if r.get("image_1") is None and NUM.match(a) and not r.get("is_multiple_answer"):
        rows.append({"problem_id": str(40000 + int(r["id"])), "problem": r["question"], "gold": a,
                     "uid": f"olympiadbench/{r['id']}"})
write("olympiad", rows)
