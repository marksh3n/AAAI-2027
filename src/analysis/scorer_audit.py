# scorer audit, source traces only. (1) regrade every finished source with a second, independent rule: the last
# \boxed{} found by brace matching, normalized as in the MATH reference grader (Hendrycks et al. 2021,
# strip_string), compared with the gold answer as strings. every trace on which it disagrees with math-verify goes
# to disagreements.csv for a person to read. (2) a fixed random sheet of cohort traces at 4,096 (half graded
# correct, half graded wrong with a \boxed answer) for two people to grade by hand, blind to the grade.
#   python src/analysis/scorer_audit.py --out results/scorer_audit [--sheet 40]
import argparse, json, os, re
import numpy as np
import pandas as pd

import inputs as I
import consistency as C


def last_boxed(text):
    # contents of the last \boxed{...} (or \fbox{...}), braces matched; None if there is none
    if not isinstance(text, str):
        return None
    i = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += text[k] == "{"
        depth -= text[k] == "}"
        if depth == 0:
            return text[j + 1:k]
    return None


def _fix_fracs(s):
    parts = s.split("\\frac")
    out = parts[0]
    for p in parts[1:]:
        out += "\\frac"
        if p[:1] == "{" or len(p) < 2:
            out += p
            continue
        a, b, rest = p[0], p[1], p[2:]
        out += "{" + a + "}" + (b + rest if b == "{" else "{" + b + "}" + rest)
    return out


def _fix_a_slash_b(s):
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    return f"\\frac{{{m.group(1)}}}{{{m.group(2)}}}" if m else s


def _fix_sqrt(s):
    return re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)


def strip_string(s):
    # the MATH reference normalization (Hendrycks et al. 2021), restated
    s = s.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    s = s.replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    if "=" in s and len(s.split("=")[0]) <= 2:
        s = s.split("=")[1]
    s = _fix_sqrt(s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    return _fix_a_slash_b(s)


def rule_grade(answer, gold):
    if answer is None:
        return False
    try:
        return strip_string(answer) == strip_string(str(gold))
    except Exception:
        return answer == gold


def load(model):
    # one row per source trace: text, gold, math-verify grade, limit-hit flag
    if model == "deepseek":
        tr = I.ds_sources().reset_index()
        return pd.DataFrame({"trace_id": tr.trace_id, "problem_id": tr.problem_id, "text": tr.text, "gold": tr.gold,
                             "mv_correct": tr.is_correct.astype(bool), "truncated": tr.truncated, "n_gen": tr.n_gen})
    probs = {str(r["problem_id"]): r for r in map(json.loads, open(f"{I.DATA}/{model}/problems.jsonl"))} \
        if os.path.exists(f"{I.DATA}/{model}/problems.jsonl") else {}
    rows = []
    for line in open(f"{I.DATA}/{model}/sources.jsonl"):
        r = json.loads(line)
        if r.get("round", 0) != 0:
            continue
        gold = r.get("gold", r.get("gold_answer", probs.get(str(r["problem_id"]), {}).get("gold")))
        for s in r["samples"]:
            rows.append({"trace_id": f"{r['problem_id']}_{s['sample_idx']}", "problem_id": str(r["problem_id"]),
                         "text": s.get("text"), "gold": gold, "mv_correct": bool(s["correct"]),
                         "truncated": bool(s["truncated"]), "n_gen": s["n_gen"]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["deepseek", "qwen3"])
    ap.add_argument("--sheet", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for m in a.models:
        df = load(m)
        if df.gold.isna().any():
            raise SystemExit(f"{m}: gold answers missing for {df.gold.isna().sum()} traces")
        df["boxed"] = df.text.map(last_boxed)
        fin = df[~df.truncated].copy()
        fin["rule_correct"] = [rule_grade(b, g) for b, g in zip(fin.boxed, fin.gold)]
        dis = fin[fin.rule_correct != fin.mv_correct]
        dis.assign(tail=dis.text.str[-400:]).drop(columns="text").to_csv(f"{a.out}/{m}_disagreements.csv", index=False)
        both = pd.crosstab(fin.mv_correct, fin.rule_correct)
        summary[m] = {"finished": len(fin), "no_boxed": int(fin.boxed.isna().sum()),
                      "agree": float((fin.rule_correct == fin.mv_correct).mean()),
                      "mv_correct_rule_wrong": int((fin.mv_correct & ~fin.rule_correct).sum()),
                      "mv_wrong_rule_correct": int((~fin.mv_correct & fin.rule_correct).sum())}
        # hand-grading sheet: cohort traces at 4,096, half graded correct, half graded wrong with a \boxed answer
        src = C.model_sources(m)
        coh = set(src.index[C.cohort_mask(src)])
        pool = fin[fin.trace_id.isin(coh)]
        rng = np.random.default_rng(a.seed)
        half = a.sheet // 2
        pick = lambda d: d.iloc[rng.permutation(len(d))[:half]]
        sheet = pd.concat([pick(pool[pool.mv_correct]), pick(pool[~pool.mv_correct & pool.boxed.notna()])])
        sheet = sheet.iloc[rng.permutation(len(sheet))]
        key = sheet[["trace_id", "mv_correct", "rule_correct"]]
        key.to_csv(f"{a.out}/{m}_sheet_key.csv", index=False)  # keep away from the graders until they are done
        blind = sheet[["trace_id", "problem_id", "gold", "boxed"]].assign(tail=sheet.text.str[-1500:],
                                                                         grader1="", grader2="")
        blind.to_csv(f"{a.out}/{m}_sheet_blind.csv", index=False)
        print(f"\n== {I.LABELS[m]}: {summary[m]}\n{both}")
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
