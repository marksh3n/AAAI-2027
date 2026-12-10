# SciBench grader: the last \boxed{} answer (already extracted by run_rollouts as s["answer"]) is parsed to a
# number and counted correct within a relative tolerance of the gold (SciBench's 5%), also accepting the gold
# scaled by a power of ten written in the unit (e.g. unit "10^{-19} J", gold 3.07, answer 3.07e-19).
# Rewrites a run_rollouts file (sources.jsonl or bank.jsonl): s["correct"] <- this grade, s["correct_mv"] keeps
# math-verify's grade, s["correct_tol1"] the 1% grade (grader audit). Truncated samples stay wrong.
# Audit fixes (after reading 50 answers graded wrong): 10\\sqrt{93} was parsed as 10, and 10.7% was not
# compared as 0.107 with a fractional gold. grade_v0.py is the version used before the audit.
#   python grade.py <problems.jsonl> <in.jsonl> <out.jsonl>
import json, math, re, sys

def unit_scale(unit):
    m = re.search(r"10\^\{?\s*([+-−]?\d+)\s*\}?", unit or "")
    return int(m.group(1).replace("−", "-")) if m else None

def strip_braced(s, cmd):
    # remove \cmd{...} with nested braces
    out, i = "", 0
    while True:
        j = s.find(cmd + "{", i)
        if j < 0:
            return out + s[i:]
        out += s[i:j]
        k, d = j + len(cmd), 0
        while k < len(s):
            d += s[k] == "{"
            d -= s[k] == "}"
            k += 1
            if d == 0:
                break
        i = k

def to_float(ans):
    if ans is None:
        return None
    s = str(ans).strip()
    for cmd in ("\\text", "\\mathrm", "\\mbox", "\\operatorname", "\\textrm"):
        s = strip_braced(s, cmd)
    s = s.replace("\\left", "").replace("\\right", "").replace("$", "").replace("~", " ").replace("\\,", "")
    s = s.replace("\\!", "").replace("\\ ", " ").replace("−", "-").replace("\\%", "").replace("%", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.split(r"\\approx|=|\\simeq|\\sim", s)[-1].strip()
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"\s*(\\times|\\cdot|\*|x)\s*10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?", r"e\2", s)
    s = re.sub(r"^10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?$", r"1e\1", s)
    # a number followed by a unit: take the number, unless what follows is math (10\sqrt{93}, 2^{10}, 3\pi)
    m = re.match(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(.*)$", s)
    if m:
        rest = m.group(2)
        if not rest.strip():
            return float(m.group(1))
        if not re.search(r"\\(sqrt|frac|pi|ln|log|exp|sin|cos|tan)|[+*/]", rest) and (rest[0].isspace() or rest[0].isalpha() or rest[0] in "\\°{"):
            return float(m.group(1))
    try:
        from math_verify import parse
        for e in parse("$" + s + "$"):
            try:
                v = float(e.evalf())
                if math.isfinite(v):
                    return v
            except Exception:
                continue
    except Exception:
        return None
    return None

def close(p, g, tol):
    return p is not None and (abs(p - g) <= tol * abs(g) if g != 0 else abs(p) <= 1e-9)

def grade(ans, gold, unit, tol):
    p, g = to_float(ans), float(gold)
    k = unit_scale(unit)
    if close(p, g, tol) or (k is not None and close(p, g * 10 ** k, tol)):
        return True
    # percent written against a fractional gold (10.7% vs 0.11), or a fraction against a gold given in %
    pct = ans is not None and "%" in str(ans) and "%" not in (unit or "")
    return p is not None and ((pct and close(p / 100, g, tol)) or ("%" in (unit or "") and "%" not in str(ans)
                                                                    and close(p * 100, g, tol)))

if __name__ == "__main__":
    probs = {json.loads(l)["problem_id"]: json.loads(l) for l in open(sys.argv[1])}
    n = c = agree_mv = agree1 = 0
    with open(sys.argv[3], "w") as f:
        for line in open(sys.argv[2]):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            p = probs[str(r["problem_id"])]
            for s in r["samples"]:
                tr = bool(s.get("truncated"))
                ok5 = (not tr) and grade(s.get("answer"), p["gold"], p["unit"], 0.05)
                ok1 = (not tr) and grade(s.get("answer"), p["gold"], p["unit"], 0.01)
                s["correct_mv"], s["correct_tol1"], s["correct"] = s.get("correct"), ok1, ok5
                n += 1; c += ok5; agree1 += ok5 == ok1; agree_mv += ok5 == bool(s["correct_mv"])
            f.write(json.dumps(r) + "\n")
    print(f"{n} samples, {c/n:.3f} correct at 5%; agrees with 1% tolerance on {agree1/n:.3f}, "
          f"with math-verify on {agree_mv/n:.3f}")
