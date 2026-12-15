# Start over or continue: every model, benchmark and cut we have

`summary.json` (from `src/neusym/start_over_summary.py`) holds, per set: S6 (branch: 6 continuations of one prefix,
majority vote, minus fresh traces voted at the same mean tokens), the free 3-re-run prize (`reach_cost.py`), the
re-run vs source accuracy of the same traces, and the source accuracy of traces still running at the cut vs the rest.
`s6_*.json`, `prize_*.json`, `capped_*.json`, `companions_*.json` are the per-set outputs of `policy.py --vote 6`,
`reach_cost.py`, `policy.py --capped` (continue vs restart under a shared token cap, sunk tokens charged, no voting)
and `policy.py --companions` (timeout rule). `readers_*.json`: `reach_reader.py --conf-dir` (per-token confidence of
the source prefixes, from the predecessor's volumes `e0-confirm` and `e0-ministral3-3b`, `outputs/confidence`).
`trend_ds_math500.json`: `start_over_summary.py --trend`, S6 at the three MATH-500 cuts on the same problems.
Bank sets use every re-run held (8 per prefix); the branch votes 6, averaged over every 6-subset.

| set | model | problems | sources | re-runs | fresh pool |
|---|---|---|---|---|---|
| e2 | DeepSeek-R1-Distill-Qwen-1.5B | 160 fresh MATH | E1 (`e1_sources.jsonl`) | `B4_results/e2_out.jsonl` | E1 (chose nothing) |
| ds_math500_c{512,2048,4096} | DeepSeek-R1-Distill-Qwen-1.5B | 87 MATH-500 | `data/hf/traces_B.jsonl` | `data/recovery_ceiling` | the bank's t0 re-runs (8 per problem) |
| ministral_c4096 | Ministral-3-3B-Reasoning | 38 MATH L4-5 | `data/ministral/sources.jsonl` | `data/ministral/bank.jsonl` | the sources (chose the problems) |
| ds_scibench_c4096 | DeepSeek-R1-Distill-Qwen-1.5B | 52 SciBench | volume `e0-r1-1-5b-scibench` sources | its `bank.jsonl` | the sources (chose the problems) |

SciBench files are regraded first: `python src/scibench/grade.py results/scibench/problems.jsonl <in> <out>`.
Where the sources chose the problems (mixed outcomes) they are a biased fresh pool: on MATH-500 they read 3-7 points
below the re-runs, so on Ministral and SciBench the branch loss is if anything understated and the prize overstated.

    python src/neusym/policy.py --e1 <sources> --bank <bank> --cut <c> --vote 6 --out s6_<set>.json
    python src/neusym/reach_cost.py --e1 <sources> --bank <bank> --cut <c> --j 1 3 --out prize_<set>.json
    python src/neusym/policy.py --e1 <sources> --bank <bank> --cut <c> --capped --out capped_<set>.json
    python src/neusym/policy.py --e1 <sources> --bank <bank> --cut <c> --companions --out companions_<set>.json
    python src/neusym/reach_reader.py --e1 <sources> --bank <bank> --cut <c> --conf-dir <dir> --out readers_<set>.json
    python src/neusym/start_over_summary.py --trend <sources>:<bank>:512,2048,4096 --out trend_ds_math500.json
    python src/neusym/start_over_summary.py --set <set>=<sources>:<bank>:<cut> [...] --e2 <e1>:<e2>:<e2_out> --out summary.json

Input sha256: traces_B.jsonl, recovery_ceiling, ministral sources/bank as listed in `inputs.sha256`.
