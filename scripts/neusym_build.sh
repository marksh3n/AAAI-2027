#!/usr/bin/env bash
# every confirmatory prefix file from the E1 traces, into results/neusym/runs with a sha256 manifest
#   scripts/neusym_build.sh <E1 sources.jsonl>   (python: $PY, default python)
set -euo pipefail
E1=$1
PY=${PY:-python}
R=results/neusym
O=$R/runs
mkdir -p $O
DS=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
QW=Qwen/Qwen3-1.7B
$PY src/neusym/sites.py --sources "$E1" --cuts $R/cuts.csv --out $O/sites
$PY src/neusym/prefixes.py inject --sites $O/sites/sites.jsonl --e1 "$E1" --t0 $R/t0/t0_deepseek_e1.jsonl \
    --peer-t0 $R/t0/t0_qwen3_e1.jsonl --tokenizer $QW --out $O
$PY - "$O" <<'EOF'
import json, sys
o = sys.argv[1]
rows = [json.loads(l) for l in open(f"{o}/inject_peer.jsonl")]
for name, keep in (("inject_peer_2v", {"clean", "consequential"}), ("inject_peer_operand", {"operand"})):
    with open(f"{o}/{name}.jsonl", "w") as f:
        for r in rows:
            if r["version"] in keep:
                f.write(json.dumps(r) + "\n")
EOF
$PY src/neusym/prefixes.py e2 --e1 "$E1" --t0 $R/t0/t0_deepseek_e1.jsonl --cuts $R/cuts.csv --out $O/e2.jsonl
$PY src/neusym/prefixes.py e2 --list stratum --e1 "$E1" --t0 $R/t0/t0_deepseek_e1.jsonl --cuts $R/cuts.csv --out $O/e2_stratum.jsonl
$PY src/neusym/prefixes.py peer --from $O/e2.jsonl --e1 "$E1" --t0 $R/t0/t0_qwen3_e1.jsonl --tokenizer $QW --tag e3 --out $O/e3.jsonl
$PY src/neusym/prefixes.py peer --from $O/e2.jsonl --e1 "$E1" --t0 $R/t0/t0_deepseek_e1.jsonl --tokenizer $DS --tag e3c --out $O/e3c.jsonl
$PY - "$O" <<'EOF'
import json, random, sys
o = sys.argv[1]
rows = [json.loads(l) for l in open(f"{o}/e3.jsonl")]
by = {}
for r in rows:
    by.setdefault(r["problem_id"], []).append(r)
with open(f"{o}/e3_3pp.jsonl", "w") as f:
    for p in sorted(by, key=int):
        for r in sorted(random.Random(f"3pp:{p}").sample(by[p], min(3, len(by[p]))), key=lambda r: r["prefix_id"]):
            f.write(json.dumps(r) + "\n")
EOF
(cd $O && shasum -a 256 *.jsonl sites/sites.jsonl > MANIFEST.sha256 && wc -l *.jsonl sites/sites.jsonl)
