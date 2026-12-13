# verified arithmetic slips (slip_scan) inside </think> of finished selection sources, by outcome and slip type
#   python src/neusym/natural_slips.py . > results/neusym/natural_slips.json
import sys, json
from collections import Counter
ROOT = sys.argv[1]
sys.path[:0] = [f"{ROOT}/src/injection"]
from slip_scan import find_claims, tag_context, slip_type
C, types = Counter(), Counter()
for line in open(f"{ROOT}/data/fresh/sources.jsonl"):
    r = json.loads(line)
    for s in r["samples"]:
        t = s["text"]
        if s["truncated"] or "</think>" not in t: continue
        cl = find_claims(t[:t.index("</think>")]); tag_context(cl)
        lab = "correct" if s["correct"] else "wrong"
        C[f"traces_{lab}"] += 1
        ok = [c for c in cl if c["status"] == "ok"]; sl = [c for c in cl if c["status"] == "slip" and c.get("context") == "main"]
        C[f"ok_{lab}"] += len(ok); C[f"slip_{lab}"] += len(sl); C[f"traces_with_slip_{lab}"] += bool(sl)
        for c in sl: types[slip_type(c["true"], c["written"])] += 1
print(json.dumps({"counts": C, "slip_types": types}, indent=1))
