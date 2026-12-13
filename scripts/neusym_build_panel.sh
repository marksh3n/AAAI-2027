#!/usr/bin/env bash
# H2 panel files for one dataset from the author's traces on it: cuts (50% of the median, as on MATH), sites,
# author versions (clean, consequential, operand) and clean + consequential for each other model
#   scripts/neusym_build_panel.sh <gsm8k|olympiad|scibench> <author sources.jsonl>   (python: $PY)
#   AUTHOR=llama8b for Llama-8B's own traces (crossed authorship with DeepSeek); default deepseek
set -euo pipefail
D=$1
SRC=$2
P=${P:-results/neusym/panel}
AUTHOR=${AUTHOR:-deepseek}
repo() { case $1 in deepseek) echo deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B;; qwen3) echo Qwen/Qwen3-1.7B;;
    llama8b) echo deepseek-ai/DeepSeek-R1-Distill-Llama-8B;; phi4) echo microsoft/Phi-4-mini-reasoning;;
    smollm3) echo HuggingFaceTB/SmolLM3-3B;; esac; }
think() { case $1 in deepseek) echo 151649;; llama8b) echo 128014;; esac; }
O=$P/runs/$D$([ $AUTHOR = deepseek ] || echo _by_$AUTHOR)
PY=${PY:-python}
mkdir -p $O
$PY - "$SRC" "$O" "$(think $AUTHOR)" <<'EOF'
import sys
sys.path.insert(0, "src/neusym")
import cuts as C
src = C.load(sys.argv[1], int(sys.argv[3]))
c = src.groupby("problem_id").n_gen.median().map(lambda m: C.cut_of(m, 0.5))
c.rename("c_p").to_frame().assign(list="mixed").to_csv(f"{sys.argv[2]}/cuts.csv")
acc = src.correct.mean() if "correct" in src else float("nan")
print(f"{len(c)} problems, {len(src)} traces, accuracy {acc:.3f}")
EOF
$PY src/neusym/sites.py --sources "$SRC" --cuts $O/cuts.csv --lists mixed --model $(repo $AUTHOR) --out $O/sites
PEERS=$([ $AUTHOR = deepseek ] && echo "qwen3 llama8b phi4 smollm3" || echo "deepseek qwen3")
for tag in $PEERS; do
    mkdir -p $O/$tag
    $PY src/neusym/prefixes.py inject --sites $O/sites/sites.jsonl --e1 "$SRC" --t0 $P/t0/t0_${AUTHOR}_$D.jsonl \
        --author-model $(repo $AUTHOR) --peer-t0 $P/t0/t0_${tag}_$D.jsonl --tokenizer $(repo $tag) --out $O/$tag
done
$PY - "$O" "$D" "$PEERS" <<'EOF'
import json, sys
o, d, peers = sys.argv[1], sys.argv[2], sys.argv[3].split()
with open(f"{o}/{d}_author.jsonl", "w") as f:
    for l in open(f"{o}/{peers[0]}/inject_author.jsonl"):
        r = json.loads(l)
        if r["version"] in ("clean", "consequential", "operand"):
            r["prefix_id"] = f"{d}/" + r["prefix_id"]
            f.write(json.dumps(r) + "\n")
for tag in peers:
    with open(f"{o}/{d}_{tag}.jsonl", "w") as f:
        for l in open(f"{o}/{tag}/inject_peer.jsonl"):
            r = json.loads(l)
            if r["version"] in ("clean", "consequential"):
                r["prefix_id"] = f"{d}/{tag}/" + r["prefix_id"][len("peer/"):]
                f.write(json.dumps(r) + "\n")
EOF
(cd $O && shasum -a 256 ${D}_*.jsonl sites/sites.jsonl > MANIFEST.sha256 && wc -l ${D}_*.jsonl && cat sites/sites_summary.json | head -20)
