#!/usr/bin/env bash
# H2x prefix files from Qwen3's own traces (E13): cuts from those traces' median length, sites with Qwen3's
# tokenizer, clean + consequential versions continued by Qwen3 (ids) and DeepSeek (re-tokenized)
#   scripts/neusym_build_h2x.sh <E13 sources.jsonl> [qwen3 t0] [deepseek t0] [out dir]   (python: $PY)
set -euo pipefail
SRC=$1
QT0=${2:-results/neusym/t0/t0_qwen3_e1.jsonl}
DT0=${3:-results/neusym/t0/t0_deepseek_e1.jsonl}
O=${4:-results/neusym/runs/h2x}
PY=${PY:-python}
mkdir -p $O
$PY - "$SRC" "$O" <<'EOF'
import sys
sys.path.insert(0, "src/neusym")
import cuts as C
src = C.load(sys.argv[1], 151668)
c = src.groupby("problem_id").n_gen.median().map(lambda m: C.cut_of(m, 0.5))
al = C.alive(src.n_gen, src.think_end.astype(float), src.problem_id.map(c))
c.rename("c_p").to_frame().assign(list="mixed").to_csv(f"{sys.argv[2]}/cuts_qwen3.csv")
print(f"qwen3 cuts: {len(c)} problems, alive share at 50% {al.mean():.3f}")
EOF
$PY src/neusym/sites.py --sources "$SRC" --cuts $O/cuts_qwen3.csv --lists mixed --model Qwen/Qwen3-1.7B --out $O/sites
$PY src/neusym/prefixes.py inject --sites $O/sites/sites.jsonl --e1 "$SRC" --author-model Qwen/Qwen3-1.7B --t0 "$QT0" \
    --peer-t0 "$DT0" --tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --out $O
$PY - "$O" <<'EOF'
import json, sys
o = sys.argv[1]
for src, dst in (("inject_author", "h2x_author"), ("inject_peer", "h2x_peer")):
    with open(f"{o}/{dst}.jsonl", "w") as f:
        for l in open(f"{o}/{src}.jsonl"):
            r = json.loads(l)
            if r["version"] in ("clean", "consequential"):
                r["prefix_id"] = "h2x/" + r["prefix_id"]
                f.write(json.dumps(r) + "\n")
EOF
(cd $O && shasum -a 256 h2x_author.jsonl h2x_peer.jsonl sites/sites.jsonl > MANIFEST.sha256 && wc -l h2x_author.jsonl h2x_peer.jsonl)
