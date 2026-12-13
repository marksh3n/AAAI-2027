# NeusymBridge runs for teammates (Dec 13)

Everything is on branch `siddhant/neusym-v6`. Each line is one `modal run` on **your own** Modal account.
`--budget` caps that run only: the guard stops admitting work at budget − $2 and kills the run at
budget − $0.50. Never start runs whose hard stops add up to more than your credit. Costs are estimates from the
E1 trace lengths ($0.23/M tokens DeepSeek, $0.68/M Qwen3 at an assumed ×1.3 length; the Qwen3 smoke running now
will correct the Qwen3 numbers).

## Setup (once)

```bash
git fetch origin && git checkout siddhant/neusym-v6
uv tool install modal && modal setup
cd results/neusym/runs && for f in *.jsonl.gz; do gunzip -kf "$f"; done && shasum -a 256 -c MANIFEST.sha256 && cd -
# every line must print OK
ds()   { E0_TAG=-neusym "$@"; }                          # DeepSeek: app/volume e0-r1-1-5b-neusym
qwen() { E0_MODEL=qwen3-1.7b E0_TAG=-neusym "$@"; }       # Qwen3:    app/volume e0-qwen3-1-7b-neusym
llama() { E0_MODEL=r1-llama-8b E0_TAG=-neusym "$@"; }    # Llama-8B: app/volume e0-r1-llama-8b-neusym
put()  { modal volume put --force "$1" "$2" "/inputs/${3:-$(basename "$2")}"; }   # put <volume> <file> [name]
modal volume create e0-r1-1-5b-neusym; modal volume create e0-qwen3-1-7b-neusym; modal volume create e0-r1-llama-8b-neusym   # "already exists" is fine
R=results/neusym/runs
```

Use `--detach` and keep the terminal open until the run prints its app URL; it then runs without you.
When a run ends, send back its outputs: `modal volume get <volume> /outputs ./out_<run>` and share the folder
(the `*_out.jsonl` and `*.ledger.json` files).

## A. Now (MATH-500 smokes; allowed before the 21:00 freeze)

| # | Run | Commands | --budget | Est. |
|---|---|---|---|---|
| A1 | DeepSeek on the 20 smoke prefixes (G-T companion) | `put e0-r1-1-5b-neusym results/neusym/smoke/transplant_author.jsonl smoke_transplant_author.jsonl`<br>`ds modal run --detach scripts/replication_modal.py --step prefixes --prefixes smoke_transplant_author.jsonl --samples 6 --budget 3` | 3 | ~$0.5 |
| A2 | Injection smoke, 10 sites × 3 versions, author | `put e0-r1-1-5b-neusym results/neusym/smoke/inject_author.jsonl smoke_inject_author.jsonl`<br>`ds modal run --detach scripts/replication_modal.py --step prefixes --prefixes smoke_inject_author.jsonl --samples 6 --budget 3` | 3 | ~$0.5 |
| A3 | Injection smoke, peer | `put e0-qwen3-1-7b-neusym results/neusym/smoke/inject_peer.jsonl smoke_inject_peer.jsonl`<br>`qwen modal run --detach scripts/replication_modal.py --step prefixes --prefixes smoke_inject_peer.jsonl --samples 6 --budget 3` | 3 | ~$1 |
| A4 | Judge parse-rate check, 24B | `put e0-r1-1-5b-neusym results/neusym/smoke/problems.jsonl smoke_problems.jsonl` (A1, A2 uploads first)<br>`ds modal run scripts/replication_modal.py --step judge --judge mistralai/Mistral-Small-24B-Instruct-2501 --prefixes smoke_transplant_author.jsonl,smoke_inject_author.jsonl --problems smoke_problems.jsonl` | 1 h cap | ~$0.5 |
| A5 | Judge parse-rate check, 8B (gated: accept the Llama 3.1 licence on HF first) | `HF_TOKEN=<your HF token>` in front of the A4 command, with `--judge meta-llama/Llama-3.1-8B-Instruct` | 1 h cap | ~$0.3 |

## B. After Siddhant posts the pre-registration freeze hash tonight (not before)

In this order; if money runs out, stop at a line and say which.

| # | Run | Upload, then run | --budget | Est. |
|---|---|---|---|---|
| B1 | **I1 author** (H2, H2b): 310 sites × 3 versions | `put e0-r1-1-5b-neusym $R/inject_author.jsonl`<br>`ds modal run --detach scripts/replication_modal.py --step prefixes --prefixes inject_author.jsonl --samples 6 --budget 9.5` | 9.5 | ~$7 |
| B2 | **I1 peer** (H2): clean + consequential | `put e0-qwen3-1-7b-neusym $R/inject_peer_2v.jsonl`<br>`qwen modal run --detach scripts/replication_modal.py --step prefixes --prefixes inject_peer_2v.jsonl --samples 6 --budget 21` | 21 | ~$17 |
| B3 | **E13** Qwen3's own traces, 168 mixed problems (H1 stratum; H2x sites) | `modal volume put --force e0-qwen3-1-7b-neusym results/neusym/mixed_problems.jsonl /inputs/problems.jsonl`<br>`qwen modal run scripts/replication_modal.py --step t0`<br>`qwen modal run --detach scripts/replication_modal.py --step sources --samples 6 --budget 9` | 9 | ~$6 |
| B4 | **E2** DeepSeek re-runs at c_p (H1) | `put e0-r1-1-5b-neusym $R/e2.jsonl`<br>`ds modal run --detach scripts/replication_modal.py --step prefixes --prefixes e2.jsonl --samples 6 --budget 8` | 8 | ~$6 |
| B5 | **E3** Qwen3 continues the same prefixes (H1) | `put e0-qwen3-1-7b-neusym $R/e3.jsonl`<br>`qwen modal run --detach scripts/replication_modal.py --step prefixes --prefixes e3.jsonl --samples 6 --budget 25` | 25 | ~$21 |
| B6 | **E2-stratum** (population D, reviewer Q4) | `put e0-r1-1-5b-neusym $R/e2_stratum.jsonl`, then B4's command with `--prefixes e2_stratum.jsonl --budget 5` | 5 | ~$3 |
| B7 | **Judges** on all prefixes (reviewer Q3) | `put e0-r1-1-5b-neusym results/neusym/e1_problems.jsonl`, then A4 / A5 with `--prefixes e2.jsonl,inject_author.jsonl --problems e1_problems.jsonl` | 1 h cap each | ~$1–2 each |
| B8 | **E3c** DeepSeek at T 1.0 from text (H1 anchor) | `put e0-r1-1-5b-neusym $R/e3c.jsonl`, then B4's command with `--prefixes e3c.jsonl --temp 1.0 --budget 8` | 8 | ~$6 |
| B9 | I1 peer, operand version (H2b for the peer) | `put e0-qwen3-1-7b-neusym $R/inject_peer_operand.jsonl`, then B2's command with `--prefixes inject_peer_operand.jsonl --budget 11` | 11 | ~$9 |
| B9b | **Second, non-Qwen peer** (R1-Distill-Llama-8B) on I1, clean + consequential (reviewer: both models are Qwen-family) | `put e0-r1-llama-8b-neusym $R/inject_llama_2v.jsonl`<br>`llama modal run --detach scripts/replication_modal.py --step prefixes --prefixes inject_llama_2v.jsonl --samples 6 --budget 20` | 20 | ~$12–18 |
| B10 | H2x continuations | files built by Siddhant from B3's output; posted when B3 is back | — | ~$10 |

### Readers (monitor audit), after B1/B4 files are on the volumes; ~$1–3 each, 2 h cap each

| # | Reader | Command |
|---|---|---|
| R1 | Author states + confidence | `ds modal run --detach scripts/replication_modal.py --step readers --mode states --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --prefixes e2.jsonl,inject_author.jsonl` |
| R2 | Peer states (Qwen3 reading the same text) | `qwen modal run --detach scripts/replication_modal.py --step readers --mode states --model Qwen/Qwen3-1.7B --prefixes e3.jsonl` |
| R3 | Forced answer | R1 with `--mode forced` |
| R4 | PRM (math-shepherd, Mistral-7B) | `put e0-r1-1-5b-neusym results/neusym/e1_problems.jsonl`, then R1 with `--mode prm --problems e1_problems.jsonl` (no `--model`) |

B1–B7 ≈ $62–64; all ≈ $87–90. If the Qwen3 smoke shows Qwen3 is dearer than assumed, run B5 with
`e3_3pp.jsonl` (3 prefixes per problem, ~$17) instead of `e3.jsonl`.
Two runs on the same volume at once are fine (each writes `/outputs/<input name>_out.jsonl`); don't start the same
line twice, and never upload a different file under a name a run has already used: the runner resumes into the
existing output file.
