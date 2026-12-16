# NeusymBridge runs for teammates (Dec 13)

Everything is on branch `siddhant/neusym-v6`. Each line is one `modal run` on **your own** Modal account.
`--budget` caps that run only: the guard stops admitting work at budget − $2 and kills the run at
budget − $0.50. Never start runs whose hard stops add up to more than your credit. Costs are estimates from the
E1 trace lengths ($0.23/M tokens DeepSeek, $0.68/M Qwen3 at an assumed ×1.3 length; the Qwen3 smoke running now
will correct the Qwen3 numbers).

## Order (updated Dec 15) — run top to bottom; stop where your credit runs out

Pull first: `git pull` on `siddhant/neusym-v6`, then redo the gunzip + `shasum -c` line in Setup (new files).
**Mark** (unchanged): A2, A3, A4, A5 (smokes, ~$2), then B1 + B2 (~$24), then B1b + B2b (~$24).

**Jaden** (B4 is done, thanks), in this order:

| Step | Runs | Cost | Why |
|---|---|---|---|
| 1 | B12, B13 (hand-off to Llama-8B and to a 32B model) | ~$13–22 | does a different family, or a 20× larger model, inherit a bad prefix? the paper's candidate headline |
| 2 | C1, C2, C2b (panel gates) | ~$11 | decide which new models and benchmarks the hand-off result covers; the cells after them need days |
| 3 | B11 (Qwen3 re-runs its own prefixes) | ~$8–12 | third model family for the start-over result |
| 4 | B7 (judges), once Mark's A4 and A5 pass; R4 (PRM) | ~$4–6 | monitor audit. Skip R1, R2, R3, R5: they run free on Siddhant's laptop |
| 5 | B5, B8, B3 (H1) | ~$33 | H1 is one paragraph in the paper now |
| 6 | K1, B9, then B4b, B5b, B8b | ~$15–18, ~$33 | checks and H1 precision, last |

| Tier (reference) | Runs | Cost | Running total |
|---|---|---|---|
| 1. H2 core | A2, A3, A4, A5 (smokes, ~$2); B1, B2 | ~$26 | $26 |
| 1b. Start-over, third family | B6 (E2-stratum); B11 (Qwen3 own prefixes) | ~$11–15 | ~$37–41 |
| 2. H2 power | B1b, B2b | ~$24 | ~$61–65 |
| 3. Panel gates | C1, C2, C2b | ~$11 | ~$72–76 |
| 4. Monitors | B7 (after A4/A5 pass); R4 | ~$4–6 | ~$76–82 |
| 5. H1 | B5, B8, B3 | ~$33 | ~$109–115 |
| 6. Checks | K1 H1 coverage (~$6–9); B9 peer operand (~$9) | ~$15–18 | ~$124–133 |
| 7. H1 precision (last) | B4b, B5b, B8b | ~$33 | ~$157–166 |
| Later (Siddhant posts files) | B10 (after B3), C3–C5 (if C1 passes), C6 (priced after C2) | ~$20 + ~$27–37 + TBD | |

Skip A1. Runs already started in the old order are fine: only the order of what is left changed. Send back every run's `/outputs` folder (see Setup) as soon as it finishes.

## Setup (once)

```bash
git fetch origin && git checkout siddhant/neusym-v6
uv tool install modal && modal setup
cd results/neusym/runs && for f in *.jsonl.gz; do gunzip -kf "$f"; done && shasum -a 256 -c MANIFEST.sha256 && cd -
# every line must print OK
ds()   { E0_TAG=-neusym "$@"; }                          # DeepSeek: app/volume e0-r1-1-5b-neusym
qwen() { E0_MODEL=qwen3-1.7b E0_TAG=-neusym "$@"; }       # Qwen3:    app/volume e0-qwen3-1-7b-neusym
llama() { E0_MODEL=r1-llama-8b E0_TAG=-neusym "$@"; }    # Llama-8B: app/volume e0-r1-llama-8b-neusym
phi()   { E0_MODEL=phi4-mini-r E0_TAG=-neusym "$@"; }    # Phi-4-mini-reasoning: e0-phi4-mini-r-neusym
smol()  { E0_MODEL=smollm3-3b E0_TAG=-neusym "$@"; }     # SmolLM3-3B: e0-smollm3-3b-neusym
put()  { modal volume put --force "$1" "$2" "/inputs/${3:-$(basename "$2")}"; }   # put <volume> <file> [name]
for v in r1-1-5b qwen3-1-7b r1-llama-8b phi4-mini-r smollm3-3b; do modal volume create e0-$v-neusym; done   # "already exists" is fine
R=results/neusym/runs
```

Use `--detach` and keep the terminal open until the run prints its app URL; it then runs without you.
When a run ends, send back its outputs: `modal volume get <volume> /outputs ./out_<run>` and share the folder
(the `*_out.jsonl` and `*.ledger.json` files).

## A. Smokes (MATH-500)

| # | Run | Commands | --budget | Est. |
|---|---|---|---|---|
| A1 | DeepSeek on the 20 smoke prefixes (G-T companion) | `put e0-r1-1-5b-neusym results/neusym/smoke/transplant_author.jsonl smoke_transplant_author.jsonl`<br>`ds modal run --detach scripts/replication_modal.py --step prefixes --prefixes smoke_transplant_author.jsonl --samples 6 --budget 3` | 3 | ~$0.5 |
| A2 | Injection smoke, 10 sites × 3 versions, author | `put e0-r1-1-5b-neusym results/neusym/smoke/inject_author.jsonl smoke_inject_author.jsonl`<br>`ds modal run --detach scripts/replication_modal.py --step prefixes --prefixes smoke_inject_author.jsonl --samples 6 --budget 3` | 3 | ~$0.5 |
| A3 | Injection smoke, peer | `put e0-qwen3-1-7b-neusym results/neusym/smoke/inject_peer.jsonl smoke_inject_peer.jsonl`<br>`qwen modal run --detach scripts/replication_modal.py --step prefixes --prefixes smoke_inject_peer.jsonl --samples 6 --budget 3` | 3 | ~$1 |
| A4 | Judge parse-rate check, 24B | `put e0-r1-1-5b-neusym results/neusym/smoke/problems.jsonl smoke_problems.jsonl` (A1, A2 uploads first)<br>`ds modal run scripts/replication_modal.py --step judge --judge mistralai/Mistral-Small-24B-Instruct-2501 --prefixes smoke_transplant_author.jsonl,smoke_inject_author.jsonl --problems smoke_problems.jsonl` | 1 h cap | ~$0.5 |
| A5 | Judge parse-rate check, 8B (gated: accept the Llama 3.1 licence on HF first) | `HF_TOKEN=<your HF token>` in front of the A4 command, with `--judge meta-llama/Llama-3.1-8B-Instruct` | 1 h cap | ~$0.3 |

## B. Main runs

In this order; if money runs out, stop at a line and say which.

| # | Run | Upload, then run | --budget | Est. |
|---|---|---|---|---|
| B1 | **I1 author** (H2, H2b): 310 sites × 3 versions | `put e0-r1-1-5b-neusym $R/inject_author.jsonl`<br>`ds modal run --detach scripts/replication_modal.py --step prefixes --prefixes inject_author.jsonl --samples 6 --budget 9.5` | 9.5 | ~$7 |
| B2 | **I1 peer** (H2): clean + consequential | `put e0-qwen3-1-7b-neusym $R/inject_peer_2v.jsonl`<br>`qwen modal run --detach scripts/replication_modal.py --step prefixes --prefixes inject_peer_2v.jsonl --samples 6 --budget 21` | 21 | ~$17 |
| B1b | **H2 top-up to K = 12** (the real peer baseline makes K = 6 underpowered) — author | `put e0-r1-1-5b-neusym $R/inject_author_k2.jsonl`<br>`ds modal run --detach scripts/replication_modal.py --step prefixes --prefixes inject_author_k2.jsonl --samples 6 --budget 9.5` | 9.5 | ~$7 |
| B2b | H2 top-up — peer | `put e0-qwen3-1-7b-neusym $R/inject_peer_2v_k2.jsonl`<br>`qwen modal run --detach scripts/replication_modal.py --step prefixes --prefixes inject_peer_2v_k2.jsonl --samples 6 --budget 21` | 21 | ~$17 |
| B3 | **E13** Qwen3's own traces, 168 mixed problems (H1 stratum; H2x sites) | `modal volume put --force e0-qwen3-1-7b-neusym results/neusym/mixed_problems.jsonl /inputs/problems.jsonl`<br>`qwen modal run scripts/replication_modal.py --step t0`<br>`qwen modal run --detach scripts/replication_modal.py --step sources --samples 6 --budget 9` | 9 | ~$6 |
| B4 | **E2** DeepSeek re-runs at c_p (H1) | `put e0-r1-1-5b-neusym $R/e2.jsonl`<br>`ds modal run --detach scripts/replication_modal.py --step prefixes --prefixes e2.jsonl --samples 6 --budget 8` | 8 | ~$6 |
| B5 | **E3** Qwen3 continues the same prefixes (H1) | `put e0-qwen3-1-7b-neusym $R/e3.jsonl`<br>`qwen modal run --detach scripts/replication_modal.py --step prefixes --prefixes e3.jsonl --samples 6 --budget 25` | 25 | ~$21 |
| B4b–B5b–B8b | **H1 top-up to K = 12** | `put e0-r1-1-5b-neusym $R/e2_k2.jsonl; put e0-r1-1-5b-neusym $R/e3c_k2.jsonl; put e0-qwen3-1-7b-neusym $R/e3_k2.jsonl`<br>`ds modal run --detach scripts/replication_modal.py --step prefixes --prefixes e2_k2.jsonl --samples 6 --budget 8`<br>`qwen modal run --detach scripts/replication_modal.py --step prefixes --prefixes e3_k2.jsonl --samples 6 --budget 25`<br>`ds modal run --detach scripts/replication_modal.py --step prefixes --prefixes e3c_k2.jsonl --samples 6 --temp 1.0 --budget 8` | 41 | ~$33 |
| B11 | **Qwen3 re-runs its own prefixes** (start-over result, third model family): 383 prefixes at 4,096 tokens on 69 problems, 6 each; the fresh pool is the existing `e0-qwen3-1-7b-rerun` t0 traces | `put e0-qwen3-1-7b-neusym $R/qwen3_own_cuts.jsonl`<br>`qwen modal run --detach scripts/replication_modal.py --step prefixes --prefixes qwen3_own_cuts.jsonl --samples 6 --budget 14` | 14 | ~$8–12 |
| B12 | **Hand-off across families**: Llama-8B continues 320 of the E2 prefixes Qwen3 continued in B5 (2 per problem, 160 problems) | `put e0-r1-llama-8b-neusym $R/handoff_llama8b.jsonl`<br>`llama modal run --detach scripts/replication_modal.py --step prefixes --prefixes handoff_llama8b.jsonl --samples 6 --budget 9` | 9 | ~$5–8 |
| B13 | **Hand-off to a 20× larger model**: DeepSeek-R1-Distill-Qwen-32B continues 160 of the same prefixes (2 per problem, 80 problems), H200 | `modal volume create e0-r1-32b-neusym; E0_MODEL=r1-32b E0_TAG=-neusym modal volume put --force e0-r1-32b-neusym $R/handoff_ds32b.jsonl /inputs/handoff_ds32b.jsonl`<br>`E0_MODEL=r1-32b E0_TAG=-neusym modal run --detach scripts/replication_modal.py --step prefixes --prefixes handoff_ds32b.jsonl --samples 6 --gpu h200 --budget 15` | 15 | ~$8–14 |
| B6 | **E2-stratum** (population D, reviewer Q4) | `put e0-r1-1-5b-neusym $R/e2_stratum.jsonl`, then B4's command with `--prefixes e2_stratum.jsonl --budget 5` | 5 | ~$3 |
| B7 | **Judges** on all prefixes (reviewer Q3) | `put e0-r1-1-5b-neusym results/neusym/e1_problems.jsonl`, then A4 / A5 with `--prefixes e2.jsonl,inject_author.jsonl --problems e1_problems.jsonl` | 1 h cap each | ~$1–2 each |
| B8 | **E3c** DeepSeek at T 1.0 from text (H1 anchor) | `put e0-r1-1-5b-neusym $R/e3c.jsonl`, then B4's command with `--prefixes e3c.jsonl --temp 1.0 --budget 8` | 8 | ~$6 |
| B9 | **I1 peer, operand version** (makes the operand control cover the author–peer contrast) | `put e0-qwen3-1-7b-neusym $R/inject_peer_operand.jsonl`, then B2's command with `--prefixes inject_peer_operand.jsonl --budget 11` | 11 | ~$9 |
| B10 | H2x continuations, **12 samples per prefix** | files built by Siddhant from B3's output; posted when B3 is back | — | ~$20 |

| K1 | **H1 coverage check** (CPU only, no GPU) | `modal run scripts/h1cov_modal.py --args "--lam2 0.5 --reps 100 --boot 200 --out results/neusym/gc/h1_coverage.json"` (writes the file locally; send it back) | — | ~$6–9 |

The edited-token log-probabilities and the no-thinking contamination check run free on Siddhant's
laptop; nothing to do.

### Readers (monitor audit), after B1/B4 files are on the volumes; ~$1–3 each, 2 h cap each

| # | Reader | Command |
|---|---|---|
| R1 | Author states + confidence | `ds modal run --detach scripts/replication_modal.py --step readers --mode states --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --prefixes e2.jsonl,inject_author.jsonl` |
| R2 | Peer states (Qwen3 reading the same text) | `qwen modal run --detach scripts/replication_modal.py --step readers --mode states --model Qwen/Qwen3-1.7B --prefixes e3.jsonl` |
| R3 | Forced answer | R1 with `--mode forced` |
| R5 | **Probe training states** (3,762 prefixes, 8× the old probe's data) | `put e0-r1-1-5b-neusym $R/probe_train_fresh.jsonl; put e0-r1-1-5b-neusym $R/probe_train_e1.jsonl`<br>`ds modal run --detach scripts/replication_modal.py --step readers --mode states --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --prefixes probe_train_fresh.jsonl,probe_train_e1.jsonl` |
| R4 | PRM (math-shepherd, Mistral-7B) | `put e0-r1-1-5b-neusym results/neusym/e1_problems.jsonl`, then R1 with `--mode prm --problems e1_problems.jsonl` (no `--model`) |

B1–B7 ≈ $62–64; all ≈ $87–90. If the Qwen3 smoke shows Qwen3 is dearer than assumed, run B5 with
`e3_3pp.jsonl` (3 prefixes per problem, ~$17) instead of `e3.jsonl`.
Two runs on the same volume at once are fine (each writes `/outputs/<input name>_out.jsonl`); don't start the same
line twice, and never upload a different file under a name a run has already used: the runner resumes into the
existing output file.

## C. Generalization panel: more continuers, more datasets

Reviewers' main complaint was scale: one benchmark, two Qwen-lineage models. C adds three non-Qwen continuers
(Llama, Phi, SmolLM) and three datasets (GSM8K, SciBench, OlympiadBench). **Gates decide which cells run, never
results**: each step below is cheap and tells us whether the next, dearer step is worth it. Costs for the new
models are estimates ($0.72/M Llama-8B, ~$0.45/M Phi, ~$0.40/M SmolLM3) until C1 measures them.

| # | Run | Commands | --budget | Est. |
|---|---|---|---|---|
| C1 | Smokes, 3 new continuers (10 MATH sites × 2 versions × 6) | `put e0-r1-llama-8b-neusym results/neusym/smoke/smoke_llama8b.jsonl; llama modal run --detach scripts/replication_modal.py --step prefixes --prefixes smoke_llama8b.jsonl --samples 6 --budget 3`<br>same with `phi` / `e0-phi4-mini-r-neusym` / `smoke_phi4.jsonl` and `smol` / `e0-smollm3-3b-neusym` / `smoke_smollm3.jsonl` | 3 each | ~$0.5–1 each |
| C2 | DeepSeek sources on the 3 new datasets (4 per problem; one volume per dataset) | for d in gsm8k scibench olympiad: `modal volume create e0-r1-1-5b-neusym-$d; E0_TAG=-neusym-$d modal volume put --force e0-r1-1-5b-neusym-$d results/neusym/panel/${d}_problems.jsonl /inputs/problems.jsonl`<br>`E0_TAG=-neusym-$d modal run scripts/replication_modal.py --step t0`<br>`E0_TAG=-neusym-$d modal run --detach scripts/replication_modal.py --step sources --samples 4 --budget 5` | 5 each | GSM8K ~$0.5, SciBench ~$2, Olympiad ~$2–3 |
| C2b | **Llama-8B as author** on GSM8K (its own traces; crossed authorship across lineages) | `modal volume create e0-r1-llama-8b-neusym-gsm8k; modal volume put --force e0-r1-llama-8b-neusym-gsm8k results/neusym/panel/gsm8k_problems.jsonl /inputs/problems.jsonl`<br>`E0_MODEL=r1-llama-8b E0_TAG=-neusym-gsm8k modal run scripts/replication_modal.py --step t0`<br>`E0_MODEL=r1-llama-8b E0_TAG=-neusym-gsm8k modal run --detach scripts/replication_modal.py --step sources --samples 4 --budget 6` | 6 | ~$2–4 |
| C3 | MATH × Llama-8B (after C1 passes) | `put e0-r1-llama-8b-neusym $R/inject_llama_2v.jsonl`<br>`llama modal run --detach scripts/replication_modal.py --step prefixes --prefixes inject_llama_2v.jsonl --samples 6 --budget 20` | 20 | ~$12–16 |
| C4 | MATH × Phi-4-mini (after C1) | `put e0-phi4-mini-r-neusym $R/inject_phi4_2v.jsonl`<br>`phi modal run --detach scripts/replication_modal.py --step prefixes --prefixes inject_phi4_2v.jsonl --samples 6 --budget 14` | 14 | ~$8–11 |
| C5 | MATH × SmolLM3 (after C1) | as C4 with `smol`, `e0-smollm3-3b-neusym`, `inject_smollm3_2v.jsonl` | 12 | ~$7–10 |
| C6 | Dataset cells: author + continuers on GSM8K, SciBench, OlympiadBench | files built by Siddhant from C2 (`scripts/neusym_build_panel.sh`) and priced from the real trace lengths; GSM8K is short (~$8–12 for all 5 models), SciBench and OlympiadBench dearer | — | posted after C2 |

Order if money is short: C1, C2 → C3, C4 → GSM8K cells → C5 → SciBench cells → OlympiadBench.
C1, C2 and C2b together cost ~$12 and settle what is feasible; please run them tonight with A/B.
