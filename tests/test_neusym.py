# neusym cuts and site selection on toy data with a one-char-per-token tokenizer. plain script, CPU only.
import os, sys
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src", "neusym"))
import cuts as C  # noqa: E402
import sites as SI  # noqa: E402
import fate as FT  # noqa: E402
import policy as PO  # noqa: E402

fails = []


def check(name, cond, extra=None):
    print(f"{'ok  ' if cond else 'FAIL'} {name}{(' -- ' + str(extra)) if extra is not None else ''}")
    if not cond:
        fails.append(name)


check("c_p rounds to 256", C.cut_of(3000, 0.5) == 1536, C.cut_of(3000, 0.5))
check("c_p floor 512", C.cut_of(600, 0.5) == 512 and C.cut_of(1000, 0.5) == 512)
n, te = pd.Series([1000, 500, 1000, 1000]), pd.Series([900.0, None, 300.0, None])
check("alive: past the cut and no </think> before it",
      C.alive(n, te, 512).tolist() == [True, False, False, True])
src = pd.DataFrame({"problem_id": ["a"] * 6 + ["b"] * 6, "n_gen": [4000] * 3 + [900] * 3 + [2000] * 6,
                    "think_end": [None] * 12, "correct": [1, 0, 1, 1, 1, 1] + [1] * 6})
frac, c, al = C.choose(src)
check("0.5 kept when most sources are alive", frac == 0.5, (frac, c.to_dict(), al.mean()))
src.loc[src.problem_id == "b", "think_end"] = 100.0
frac, c, al = C.choose(src)
check("0.4 when fewer than half are alive at 0.5", frac == 0.4 and al.mean() < 0.5, (frac, round(al.mean(), 3)))

tok_bytes, digits = (lambda i: chr(i).encode()), {str(d): ord(str(d)) for d in range(10)}
pad = "Let us think about this carefully, step by step. " * 4
text = (pad + "First 5*11 = 55 for the side.\n" + pad[:60] + "We get 7*6 = 42 here.\n"
        + "Then the total is 42 plus one.\nDone.</think>The answer.")
trace = {"trace_id": "7_0", "problem_id": "7", "text": text, "token_ids": [ord(ch) for ch in text],
         "n_gen": len(text) + 1, "truncated": False, "is_correct": True}
a = SI.defaults()
out, st = SI.select([trace], {"7": 4096}, tok_bytes, digits, a)
check("one site found", len(out) == 1, st)
if out:
    s = out[0]["sites"]
    cs, bn, op = s["consequential"], s["unused"], s["operand"]
    check("site is the reused 42", cs["value"] == "42" and text[cs["value_char"]:cs["value_char"] + 2] == "42")
    check("prefix ends after the site's line", text[out[0]["trunc_tok"] - 1] == "\n"
          and text[:out[0]["trunc_tok"]].endswith("= 42 here.\n"))
    check("unused partner is the earlier 55", bn is not None and bn["value"] == "55"
          and bn["edit_tok"] < cs["edit_tok"])
    check("operand control edits the 6 of 7*6 and leaves 42", op is not None and op["value"] == "6"
          and text[op["value_char"]] == "6" and op["edit_tok"] < cs["edit_tok"]
          and op["claim_value_after"] != "42" and op["edited_value"] not in ("6", "0"),
          op and (op["edited_value"], op["claim_value_after"]))
    ids = SI.Ids(trace["token_ids"], text, tok_bytes, digits)
    e = text[:cs["value_char"] + cs["digit_index"]] + cs["edited_value"][cs["digit_index"]] \
        + text[cs["value_char"] + cs["digit_index"] + 1:]
    new, _ = ids.encode(e)
    check("edit swaps exactly one id", sum(x != y for x, y in zip(new, ids.ids)) == 1)
out, st = SI.select([trace], {"7": 300}, tok_bytes, digits, a)
check("no site when its line ends after c_p", not out, st["skipped"])
same = dict(trace, text=text.replace("= 42 here.", "= 42 so 42 here."))
same["token_ids"] = [ord(ch) for ch in same["text"]]
out, st = SI.select([same], {"7": 4096}, tok_bytes, digits, a)
check("no site when the value is reused on its own line", not out, st["skipped"])
bad = dict(trace, token_ids=trace["token_ids"][:-3])
out, st = SI.select([bad], {"7": 4096}, tok_bytes, digits, a)
check("ids that do not decode to the text are excluded", st["excluded"] == {"ids do not decode to the text": 1})

prob = "Find the total of the side lengths."
L = lambda c, v="consequential", o=None: FT.label(c, v, "42", "47", "7*6", prob, o)
check("fate: edited value first is propagated", L("So 47 plus 1 is 48, wait 42.")["fate"] == "propagated"
      and L("So 47 plus 1 is 48, wait 42.")["later_repaired"])
check("fate: recomputed true value is repaired", L("Check: 7*6 = 42, so 43.") == {"fate": "repaired", "recomputed": True})
check("fate: true value without recomputing is repaired, not recomputed", L("Then 42 + 1 = 43.")["recomputed"] is False)
check("fate: neither value is bypassed", L("Another approach gives 13.")["fate"] == "bypassed")
check("fate: a value in the problem is unclassifiable", FT.label("47", "consequential", "42", "47", "7*6",
      "A side is 42 long.")["fate"] == "unclassifiable")
check("fate: operand control follows the false claim", L("so 56 then", "operand", "56")["followed_operand"]
      and not L("42 then 56", "operand", "56")["followed_operand"])
check("fate: 420 is not 42", L("The area is 420.")["fate"] == "bypassed")

check("vote: plurality right", PO.vote([("3", True), ("3", True), ("5", False)]) == 1.0)
check("vote: tie split evenly", PO.vote([("3", True), ("5", False)]) == 0.5)
check("vote: no answers is wrong", PO.vote([(None, False)]) == 0.0)
f = PO.restart_frontier([("3", True, 100), ("5", False, 300)])
check("restart frontier: k=1 mean, k=2 tie", f[1] == (0.5, 200.0) and f[2] == (0.5, 400.0))
check("branch: cut plus all continuation tokens", PO.branch([(50, [("3", True, 10), ("3", True, 20), ("4", False, 5)])]) == (1.0, 85.0))
check("interpolate restart at cost", PO.at_cost([f], 300.0) == (0.5, True))

tr = [("3", True, 1000), ("5", False, 9000)]
check("timeout: long trace replaced by the other", PO.timeout(tr, 5000) == (1.0, (1000 + 5000 + 1000) / 2))
pb = {"traces": tr, "prefixes": {1: (500, [("5", False, 8000), ("3", True, 900), ("5", False, 7000)])}}
acc, cost = PO.guided(pb, j=1, cap=4096)
check("guided: restart when the capped re-run runs long, continue when it finishes",
      abs(acc - (2 * 1.0 + 0.0) / 3) < 1e-9)

print(f"\n{'all passed' if not fails else f'{len(fails)} FAILED: {fails}'}")
sys.exit(1 if fails else 0)
