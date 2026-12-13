# NeusymBridge runs: who runs what, in which order

Every run below is one `modal run` on your own Modal account. Each run has its own spend ledger, so `--budget` is
the cap **for that run**, not your credit: the guard stops starting new prefixes at budget − $2 and stops
everything at budget − $0.50. Never let the sum of the hard stops of runs going at once exceed your credit.

Setup once: `uv tool install modal && modal setup`, then from the repo root on branch `siddhant/neusym-v6`.

```bash
ds()   { E0_TAG=-neusym "$@"; }                         # DeepSeek app, volume e0-r1-1-5b-neusym
qwen() { E0_MODEL=qwen3-1.7b E0_TAG=-neusym "$@"; }      # Qwen3 app,   volume e0-qwen3-1-7b-neusym
modal volume create e0-r1-1-5b-neusym; modal volume create e0-qwen3-1-7b-neusym
put()  { modal volume put --force "$1" "$2" "/inputs/$(basename "$2")"; }   # put <volume> <local file>
```

Costs are estimates from the selection traces' remaining lengths at $0.23/M (DeepSeek) and $0.68/M (Qwen3,
×1.3 length, a guess the smoke replaces). Send back each run's `/outputs/*_out.jsonl` and its `.ledger.json`
(`modal volume get <volume> /outputs ./out_<name>`).

## Tonight, before 21:00: smokes (MATH-500 only, allowed before the pre-registration)

| # | Run | Command | Hard stop | Est. |
|---|---|---|---|---|
| S1 | **G-T** Qwen3 transplant smoke, 20 prefixes × 6 | `put e0-qwen3-1-7b-neusym results/neusym/smoke/transplant_peer.jsonl`<br>`qwen modal run --detach scripts/replication_modal.py --step prefixes --prefixes transplant_peer.jsonl --samples 6 --budget 4.5` | $4.00 | ~$1 |
| S2 | DeepSeek on the same 20 (|r_P − r_M|, informational) | `put e0-r1-1-5b-neusym results/neusym/smoke/transplant_author.jsonl`<br>`ds modal run --detach scripts/replication_modal.py --step prefixes --prefixes transplant_author.jsonl --samples 6 --budget 3` | $2.50 | ~$0.4 |
| S3 | Injection smoke, 10 sites × 3 versions, both models | `put` `inject_author.jsonl` / `inject_peer.jsonl` from `results/neusym/smoke/`, then the same step with `--prefixes inject_author.jsonl` (ds) and `inject_peer.jsonl` (qwen), `--samples 6 --budget 3` each | $2.50 each | ~$1.5 |

| S4 | Judge prompt check on MATH-500 (parse rate only), both judges | `put` the four smoke files, then `ds modal run scripts/replication_modal.py --step judge --judge mistralai/Mistral-Small-24B-Instruct-2501 --prefixes transplant_author.jsonl,inject_author.jsonl --problems problems.jsonl` (put `results/neusym/smoke/problems.jsonl` too); again with `--judge meta-llama/Llama-3.1-8B-Instruct` and `HF_TOKEN=<your token>` in front (Llama is gated: accept its licence on HF first) | 1 h timeout ≈ $4.40 | ~$0.5 each |

G-T passes if: ≥ 95% of continuations end parseably or at the cap; $/M ≤ 0.75; mean r_P ≤ 0.95 (else F1:
R1-Distill-Llama-8B is the peer). Injection smoke passes if ≥ 95% parseable, both models, all versions.

## After the pre-registration commit (tonight, after 21:00): confirmatory runs, in priority order

Prefix files: Siddhant runs `scripts/neusym_build.sh <E1 sources.jsonl>` once E1 is done; it writes every file
below to `results/neusym/runs/` with `MANIFEST.sha256`, committed before any launch. `put` each file on the
volume of the model that continues it. Stop at any line if money runs out; the order is the cut order.

| # | Run | Prefix file | Model | K | Hard stop | Est. |
|---|---|---|---|---|---|---|
| 1 | **I1 + operand control, author** (H2, H2b) | `inject_author.jsonl` | ds | 6 | $9 | ~$7 |
| 2 | **I1, peer**, clean + consequential (H2) | `inject_peer_2v.jsonl` | qwen | 6 | $22 | ~$18 |
| 3 | **E13** Qwen3's own sources, 168 mixed problems (both-mixed stratum, D_P precondition) | `put` `results/neusym/mixed_problems.jsonl` as `/inputs/problems.jsonl`; `qwen modal run scripts/replication_modal.py --step t0`; `qwen modal run --detach ... --step sources --samples 6 --budget 9` | qwen | 6 | $8.50 | ~$7 |
| 4 | **E2** DeepSeek re-runs at c_p (H1, D_M) | `e2.jsonl` | ds | 6 | $8 | ~$6 |
| 5 | **E3** Qwen3 transplant at c_p (H1) | `e3.jsonl` | qwen | 6 | $28 | ~$18–24 |
| 6 | **E3c** DeepSeek at T 1.0 from re-tokenized text (H1 anchor; temperature row) | `e3c.jsonl`, add `--temp 1.0` | ds | 6 | $8 | ~$6 |
| 7 | **E2-stratum** DeepSeek re-runs on the 200 non-mixed problems (population D, Cvg9 Q4) | `e2_stratum.jsonl` | ds | 6 | $4 | ~$2.5 |
| 8 | **Judges** on every E2 prefix and injection triple (Cvg9 Q3) | `--step judge --prefixes e2.jsonl,inject_author.jsonl --problems e1_problems.jsonl`, once per judge | — | — | 1 h each | ~$1–2 each |
| 9 | **H2x** Qwen3-authored sites from run 3: clean + consequential, Qwen3 (ids) and DeepSeek (re-tokenized) | `h2x_author.jsonl` (qwen), `h2x_peer.jsonl` (ds) | both | 6 | $12 / $5 | ~$10 |
| 10 | I1 peer, operand version (H2b sensitivity) | `inject_peer_operand.jsonl` | qwen | 6 | $11 | ~$9 |

Total for 1–9 ≈ $76–84; past the money stop, cut 9, then 6, then 10. If the G-T smoke prices Qwen3 above the guess, run E3 with at most 3 prefixes per
problem (`e3_3pp.jsonl`) before cutting anything else.
