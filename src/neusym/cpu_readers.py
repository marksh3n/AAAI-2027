# text readers on a prefix file (pre-registration §5), CPU only; the prefix text is decoded from its ids
#   log_len      log prefix tokens
#   compress     zlib compressed / raw bytes (repetition)
#   wait_rate    "wait" per 1,000 tokens
#   s_math       verified slip present, log(1 + verified claims), \boxed present (slip_scan; never the gold)
#   python src/neusym/cpu_readers.py --prefixes <file> [--author-model ..] --out <rows.jsonl>
import argparse, json, os, re, sys, zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "injection")]
import prefixes as PF  # noqa: E402
import sites as SI  # noqa: E402
from slip_scan import find_claims  # noqa: E402

WAIT = re.compile(r"\bwait\b", re.I)


def features(text, n_tok):
    raw = text.encode()
    claims = find_claims(text)
    return {"log_len": float(np.log(n_tok)), "compress": len(zlib.compress(raw, 9)) / max(len(raw), 1),
            "wait_rate": 1000 * len(WAIT.findall(text)) / max(n_tok, 1),
            "slip": float(any(c["status"] == "slip" for c in claims)),
            "log_verified": float(np.log1p(sum(c["status"] == "ok" for c in claims))),
            "boxed": float("\\boxed" in text)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefixes", required=True)
    ap.add_argument("--author-model", default=SI.MODEL)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    decode = PF.Decoder(SI.tokenizer(a.author_model)[0])
    with open(a.out, "w") as f:
        for r in map(json.loads, open(a.prefixes)):
            ids = r["prefix_gen_token_ids"]
            f.write(json.dumps({"prefix_id": r["prefix_id"], "problem_id": r["problem_id"], "version": r.get("version"),
                                "text": None, **features(decode(ids), len(ids))}) + "\n")


if __name__ == "__main__":
    main()
