# fresh problems for the confirmation run: MATH test problems at levels 3-5 that are not in MATH-500, gold = the
# last \boxed{} of the reference solution (as MATH-500 does). seeded shuffle, so a sources run stopped by its budget
# is a random subset. problem ids start at 10000 so they never meet MATH-500's
#   python src/replication/fresh_problems.py --math <dir of hendrycks_math test parquets> --math500 <test.jsonl> \
#       --out data/fresh/problems.jsonl
import argparse, glob, hashlib, json, os, random
import pandas as pd


def last_boxed(text):
    i = text.rfind("\\boxed")
    j = text.find("{", i) if i >= 0 else -1
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += text[k] == "{"
        depth -= text[k] == "}"
        if depth == 0:
            return text[j + 1:k]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--math", required=True)
    ap.add_argument("--math500", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", default="3,4,5")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0, help="start after this many shuffled problems (batch 2: 600)")
    a = ap.parse_args()
    df = pd.concat([pd.read_parquet(f).assign(subject=os.path.basename(os.path.dirname(f)))
                    for f in sorted(glob.glob(os.path.join(a.math, "*", "test-*.parquet")))], ignore_index=True)
    used = {json.loads(line)["problem"].strip() for line in open(a.math500)}
    df["lv"] = df.level.str.extract(r"(\d)")[0]
    df = df[~df.problem.str.strip().isin(used) & df.lv.isin(a.levels.split(","))].reset_index(drop=True)
    df["gold"] = df.solution.map(last_boxed)
    df = df[df.gold.notna()].reset_index(drop=True)
    rows = [{"problem_id": str(10000 + i), "problem": r.problem, "gold": r.gold, "level": r.lv,
             "subject": r.subject, "uid": f"test/{r.subject}/{i}"} for i, r in df.iterrows()]
    random.Random(a.seed).shuffle(rows)
    rows = rows[a.skip: a.skip + a.n]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    lv = pd.Series([r["level"] for r in rows]).value_counts().sort_index().to_dict()
    print(f"{len(df)} eligible, wrote {len(rows)} {lv} -> {a.out}\nsha256 {sha}")


if __name__ == "__main__":
    main()
