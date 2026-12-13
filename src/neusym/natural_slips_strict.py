# natural slips under the H2 site rules: true and written positive integers of the same length >= 2 that
# differ in one digit, the written value reused later in </think> and written nowhere before the claim
#   python src/neusym/natural_slips_strict.py . > results/neusym/natural_slips_strict.json
import json, re, sys
ROOT = sys.argv[1]
sys.path[:0] = [f"{ROOT}/src/injection"]
from slip_scan import find_claims, tag_context
n, rows = 0, []
for path in ("data/fresh/sources.jsonl", "data/neusym/e1_sources.jsonl"):
    for line in open(f"{ROOT}/{path}"):
        r = json.loads(line)
        if r.get("round", 0) != 0:
            continue
        for s in r["samples"]:
            t = s["text"]
            if s["truncated"] or "</think>" not in t:
                continue
            n += 1
            th = t[:t.index("</think>")]
            cl = find_claims(th)
            tag_context(cl)
            for c in cl:
                if c["status"] != "slip" or c.get("context") != "main":
                    continue
                tr, wr = c["true"], c["written"]
                if tr.denominator != 1 or wr.denominator != 1 or tr <= 0 or wr <= 0:
                    continue
                a, b = str(tr.numerator), str(wr.numerator)
                if len(a) != len(b) or len(a) < 2 or sum(x != y for x, y in zip(a, b)) != 1:
                    continue
                if not th[c["start"]:c["end"]].endswith(b):
                    continue
                pat = re.compile(rf"(?<![\d.]){b}(?![\d.])")
                if any(pat.finditer(th, 0, c["start"])) or not any(pat.finditer(th, c["end"])):
                    continue
                rows.append({"source": path, "problem_id": r["problem_id"], "sample_idx": s["sample_idx"],
                             "trace_correct": bool(s["correct"]), "statement": c["statement"], "true": a})
print(json.dumps({"finished_traces": n, "slips": len(rows), "in_correct_traces": sum(x["trace_correct"] for x in rows),
                  "rows": rows}, indent=1))
