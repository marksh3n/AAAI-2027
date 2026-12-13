#!/usr/bin/env bash
# H2 panel files for one dataset from DeepSeek's traces on it: cuts (50% of the median, as on MATH), sites,
# author versions (clean, consequential, operand) and clean + consequential for each peer
#   scripts/neusym_build_panel.sh <gsm8k|olympiad|scibench> <DeepSeek sources.jsonl>   (python: $PY)
set -euo pipefail
D=$1
SRC=$2
P=${P:-results/neusym/panel}
O=$P/runs/$D
PY=${PY:-python}
mkdir -p $O
$PY - "$SRC" "$O" <<'EOF'
import sys
sys.path.insert(0, "src/neusym")
import cuts as C
src = C.load(sys.argv[1])
c = src.groupby("problem_id").n_gen.median().map(lambda m: C.cut_of(m, 0.5))
c.rename("c_p").to_frame().assign(list="mixed").to_csv(f"{sys.argv[2]}/cuts.csv")
acc = src.correct.mean() if "correct" in src else float("nan")
print(f"{len(c)} problems, {len(src)} traces, accuracy {acc:.3f}")
EOF
$PY src/neusym/sites.py --sources "$SRC" --cuts $O/cuts.csv --lists mixed --out $O/sites
for peer in qwen3:Qwen/Qwen3-1.7B llama8b:deepseek-ai/DeepSeek-R1-Distill-Llama-8B phi4:microsoft/Phi-4-mini-reasoning smollm3:HuggingFaceTB/SmolLM3-3B; do
    tag=${peer%%:*}
    mkdir -p $O/$tag
    $PY src/neusym/prefixes.py inject --sites $O/sites/sites.jsonl --e1 "$SRC" --t0 $P/t0/t0_deepseek_$D.jsonl \
        --peer-t0 $P/t0/t0_${tag}_$D.jsonl --tokenizer ${peer#*:} --out $O/$tag
done
$PY - "$O" "$D" <<'EOF'
import json, sys
o, d = sys.argv[1:]
with open(f"{o}/{d}_author.jsonl", "w") as f:
    for l in open(f"{o}/qwen3/inject_author.jsonl"):
        r = json.loads(l)
        if r["version"] in ("clean", "consequential", "operand"):
            r["prefix_id"] = f"{d}/" + r["prefix_id"]
            f.write(json.dumps(r) + "\n")
for tag in ("qwen3", "llama8b", "phi4", "smollm3"):
    with open(f"{o}/{d}_{tag}.jsonl", "w") as f:
        for l in open(f"{o}/{tag}/inject_peer.jsonl"):
            r = json.loads(l)
            if r["version"] in ("clean", "consequential"):
                r["prefix_id"] = f"{d}/{tag}/" + r["prefix_id"][len("peer/"):]
                f.write(json.dumps(r) + "\n")
EOF
(cd $O && shasum -a 256 ${D}_*.jsonl sites/sites.jsonl > MANIFEST.sha256 && wc -l ${D}_*.jsonl && cat sites/sites_summary.json | head -20)
