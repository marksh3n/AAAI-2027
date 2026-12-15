# Pre-registration: what a verified error costs, and for whom

**Frozen Sun Dec 13, 2026**, before any continuation of a listed problem existed. This commit's hash is the
registration cited in the paper; any later change is a dated amendment listed in the appendix.
Team sign-off (Dec 13, 2026): operand control (§3), stratum 200 (§1), Holm family (§7), thresholds and
hosting (§9) accepted.

**Seen before this file.** (i) Outcomes of the fresh-600 *selection sources* (6 DeepSeek traces per problem,
`data/fresh/sources.jsonl`, sha256 `8d3aeba2…`), used only to choose problems and cuts. (ii) Counts of eligible
injection sites and controls in those selection sources (`results/neusym/sites_dev_selection_sources.json`) and
their natural-slip rates, used only to size the design. (iii) The E1 traces (§1; `data/neusym/e1_sources.jsonl`, sha256 `a5b46176…`, $2.96),
used only to form prefixes and sites: G-I passed with 310 sites from 183 problems (`results/neusym/runs/gate_GI.json`);
prefix files and their hashes in `results/neusym/runs/MANIFEST.sha256`. (iv) The MATH-500 Qwen3 transplant smoke
(G-T; no listed problem): passed, Qwen3 stays the peer, K_P = 6 (`results/neusym/smoke/gt/gate_GT.json`). No continuation of any prefix of the problems below exists. Earlier MATH-500 work under another cohort
rule informs the expectations and enters no test.

## 1. Problems, traces, cuts, prefixes

- **Lists** (`results/neusym/problems.json`, `src/neusym/cuts.py`): *mixed* = the 168 fresh-600 problems with
  1–5 of 6 selection sources correct (sha256 `143bed1e…`); *stratum* = 200 of the 432 non-mixed problems,
  `random.Random(0).sample` over ids sorted as integers (sha256 `82c55230…`), used **only** as H2 site sources,
  unweighted, inclusion probability 200/432 reported; a mixed-only H2 estimate is always reported beside it.
- **Batch 2** (residual money only): the next 600 problems of the seed-0 shuffle that produced fresh-600
  (`fresh_problems.py --skip 600`; `results/neusym/batch2_problems.jsonl`, sha256 `ba9f0659…`); same rules; the
  analysis set is the union, batch-2 problems in list order, those complete by Sat Dec 19 23:59; n reported.
- **E1 traces:** 5 new DeepSeek traces per listed problem (368; `results/neusym/e1_problems.jsonl`, sha256
  `f860deaf…`), T 0.7, top-p 0.95, sampled ids stored, per-prefix seed stream with base 1 (the selection sources
  used base 0, so no trace repeats).
- **Cut** c_p = 50% of the problem's selection-source median length, rounded to the nearest 256 tokens, ≥ 512;
  40% if fewer than half of all selection sources are alive at their c_p (observed 91.7% alive: 50% applies).
  Alive at c: more than c tokens generated and no `</think>` among the first c ids. Values in
  `results/neusym/cuts.csv` (sha256 `33da947d…`); median 3,712 (mixed) and 1,024 (stratum) tokens.
- **Prefixes (H1):** E1 traces alive at c_p; up to 4 per problem by seeded draw; problems with ≥ 2 enter. A
  cut that splits a UTF-8 character moves back to the last token that completes one, for every model alike.
- **Caps:** every continuation may bring its trace to 32,768 generated tokens (cap = 32,768 − prefix tokens),
  counted in the continuing model's tokens.

## 2. Models, sampling, outcome

- Author M: DeepSeek-R1-Distill-Qwen-1.5B. Peer P: Qwen3-1.7B, thinking mode. All runs T 0.7, top-p 0.95
  (Qwen3's card recommends 0.6; stated in the paper), except the anchor at T 1.0 (§4).
- M continues from stored ids. P reads the decoded prefix re-tokenized after its own chat template (same
  instruction line, prompt ending in `<think>\n`); every peer prefix must decode back to the exact text (echo).
- K = 6 continuations per prefix per model (halves 3 + 3). K_P = 8 if the MATH-500 smoke gives mean r_P > 0.90
  and the budget allows, decided before any confirmatory run.
- **F1:** if the Qwen3 smoke (20 MATH-500 prefixes) fails any of ≥ 95% parseable or at cap, $/M ≤ 0.75, projected
  transplant cost ≤ $25, mean r_P ≤ 0.95, R1-Distill-Llama-8B becomes P.
- **Outcome:** correct = ends within the cap and the repo grader matches gold; cap hits are wrong. Sensitivity:
  "finishes" and "correct given finishes".

## 3. H2 (co-primary, reported first): the cost of a verified, reused error, for author and peer

**Sites** (`src/neusym/sites.py`; inject.py's `candidates` unchanged): a claim "a op b = d" inside `<think>` that
slip_scan verifies exactly, d an integer of ≥ 2 digits, written again later in the trace and nowhere before,
first reuse ≤ 256 tokens after it, edit token in [128, 16,384]; the claim's line ends before c_p and d is not
written again on that line; the last such claim per trace; ≤ 2 traces per problem by seeded draw; finished
traces only. Population: claims **load-bearing in the author's own trace**.

**Versions,** all truncated at the end of the claim's line, so they share one prefix up to a single token:
- *clean*;
- *consequential*: one non-leading digit of d changed to a value written nowhere in the trace;
- *operand* (control): one digit of the claim's last integer operand changed (a non-leading digit if it has
  ≥ 2 digits; never to a leading 0) so the claim evaluates to a value ≠ d. The checker certifies this claim
  false too, but the value the trace goes on to use, d, is still right.
Identity checks on every version: exactly one id differs from clean for M, exactly one re-tokenized id for P,
the edited character is the intended digit, and the text length is unchanged.

**Estimand δ_M − δ_P.** For each model k: y_skv ~ Binomial(K, Φ(μ_k + u_sk − δ_k·1[v = consequential])),
u_sk ~ N(0, σ²_k), a random intercept per site; marginal ML by Gauss–Hermite (30 nodes). Problem-cluster
bootstrap, 2,000 refits, 95% percentile interval; logit link as sensitivity.
**Validation (G-C, Wed Dec 16 18:00, simulated data with the observed design):** mean δ̂_M − δ̂_P within ±0.05
of 0 under equal δ with intercept gaps 0–1.0, and within 0.05 of 0.20 under a true gap of 0.20; else H2 is
reported on φ only, labelled descriptive. Run on Dec 13 with `src/neusym/harm.py` (300 reps per case, 290 sites,
2 per problem, normal and skewed site effects): **PASS**, |bias| ≤ 0.008 in all 12 cases
(`results/neusym/gc/h2_gc.json`); re-run on the frozen code. **Power:** the gap's SD is ≈ 0.075 probit at 290
sites, so the 95% interval is about ±0.15 and a gap of ≈ 0.21 is detected with 80% power; smaller gaps can
end in reading (3).
**Decision rules, in this order:** (1) lower bound > 0: "the author pays more for the error, beyond ability";
(2) upper bound < 0: "the peer pays more"; (3) otherwise "no difference detected", interval stated; "small at
most" only if the interval lies within ±0.15 probit. Expectation (a guess): the author pays more.

**Descriptive.** φ_k = 1 − Σ r̂_k(consequential) / Σ r̂_k(clean) ("baseline-normalised"); Δ_k in points; φ_P/φ_M
(log scale); φ by whether a and b are written on the edited line; φ by 1 vs ≥ 2 later reuses in the source;
share of sites with all-correct clean runs for each model; the mixed-only estimate.

**Fate** (`src/neusym/fate.py`; descriptive), per continuation, using slip_scan's matching of every written form
of a number: on *consequential*, the first of d or d′ decides: **repaired** (d first; "recomputed" when a claim
with the same left side evaluates to d), **propagated** (d′ first; "later repaired" if d follows), **bypassed**
(neither); **unclassifiable** if d or d′ is in the problem statement. On *clean* and *operand*: d reused or not;
on *operand*, also whether the false claim's value is written before d ("followed the operand"). 50 labels
audited by hand.

**Gate G-I:** ≥ 300 sites from ≥ 150 problems; 150–299 sites: run all; < 150: H2 descriptive (fallback F3).
**Passed Dec 13:** 310 sites from 183 problems (170 / 98 mixed, 140 / 85 stratum), operand controls on 309.

### H2b (Holm secondary): does it matter that the false value is reused?
DeepSeek: φ_consequential − φ_operand > 0, paired by site, problem-cluster bootstrap. Both edits make the same
claim false at the same place; only the dependency (d reused later) separates them. Sensitivity: the latent-
scale contrast; the peer's contrast where its operand runs exist.

### H2x (Holm secondary): author or model? The crossed design
Qwen3 also writes: sites from Qwen3's own E13 traces on the 168 mixed problems, same rules (its own tokenizer,
c_p from the median of those traces); clean and consequential versions continued by Qwen3 (ids) and by DeepSeek
(re-tokenized), K = 6. With δ_{k|a} the latent harm to continuer k on prefixes written by a, fitted as above on
the 168 mixed problems: **A = ½[(δ_{M|M} − δ_{M|P}) + (δ_{P|P} − δ_{P|M})] > 0**, bootstrap over problems shared
by both directions. A > 0 means each model pays more on its own prefixes, which "DeepSeek is more fragile"
cannot produce; the model main effect ½[(δ_{M|M} + δ_{M|P}) − (δ_{P|P} + δ_{P|M})] is reported beside it.
Expected yield from Qwen3's MATH-500 traces under these rules (285 sites from 179 of 367 problems, operand
control on all; `results/neusym/h2x_dev/`): ~130 sites from ~80 of the 168 problems. **Gate:** < 60 problems
with sites in both directions → H2x descriptive, p = 1 in Holm.

## 4. H1 (co-primary, reported second): how much of the author's ceiling a peer reaches

On the 168 mixed problems (plus batch 2 if run), prefixes of §1, K = 6 per model.
- **D** (`src/neusym/shared.py`): D̂ = Σ_p (m_p−1) σ̂²_b / Σ_p (m_p−1)(σ̂²_b + σ̂²_w), σ̂²_b the within-problem
  split-half covariance averaged over the 10 balanced 3 + 3 splits, σ̂²_w = mean K/(K−1)·r̂(1−r̂).
- **ρ̂²** = T1·T2 / (T3·T4) over disjoint halves (T1 = Σ S(A_M, A_P), T2 = Σ S(B_M, B_P), T3 = Σ S(A_M, B_M),
  T4 = Σ S(A_P, B_P)), each product averaged over the 10 balanced 3 + 3 splits; signed ρ̂ reported; negatives
  kept. Name: the *peer-reachable share of the author's ceiling*.
- **ρ²_rel = ρ̂² / ρ²_ref,bc**, ρ²_ref the value under one shared latent r_k = F(a_kp + b_k z), for the references
  probit-normal, logit-normal and probit-t₃ (a_kp from each problem's mean with an add-0.5 correction, b_k from
  D_k; Gauss–Hermite); bias-corrected as 2ρ²_ref − mean over 10 datasets simulated from the fitted shared model
  with the observed m_p and K, inside every bootstrap draw. Implied λ̄ = √ρ²_rel. Main text: probit-normal value
  and λ̄; the other references, the correction and Fieller in the appendix; the decision uses all three.
- **Test:** problem-cluster bootstrap, 2,000 draws, references refitted per draw; percentile intervals.
- **Preconditions** (else reported, not read): D_M and D_P lower bounds ≥ 0.15; < 1% of draws with T3 ≤ 0 or
  T4 ≤ 0; G-C: for every reference |mean ρ̂²_rel,bc − truth| ≤ 0.05 under full sharing (gaps 0–1.2) and ≤ 0.07 at
  λ = 0.8, also with a problem-varying slope (sd 0.4) and a flatter peer (D_P ≈ 0.2). If G-C fails, the
  bivariate-probit random-effects ML is confirmatory; if that fails too, ρ²_rel is descriptive.
  **G-C run Dec 13** (`src/neusym/shared.py`, 100 reps per case, 168 problems, m_p 2–4, K = 6;
  `results/neusym/gc/h1_gc.json`): ρ̂²_rel,bc is within 0.05 under full sharing at gaps 0 and 0.6 (all three
  references), at gap 1.2 for probit-normal only, and at λ = 0.8 (all three); it **fails** at gap 1.2 for
  logit-normal (+0.10) and probit-t₃ (+0.05), with a flatter peer for logit-normal and probit-t₃ (+0.06), and
  with problem-varying slopes drawn independently for the two models (−0.10 to −0.12, all references). The
  uncorrected ratio and the ratio to ρ̂² simulated under the fitted shared model are biased upward by 0.07–0.15
  in the full-sharing cases and are not used. **Hence, by the rule above:** the bivariate-probit
  random-effects model is implemented and put through the same G-C by the code freeze (Wed Dec 16 21:00); if it
  passes, it is H1's confirmatory analysis with the same decision rules; if not, H1 is reported descriptively
  (ρ̂²_rel,bc with these biases stated beside it) and the familywise statement covers H2 alone.
- **Decision rules, in order:** (1) *predominantly shared*: lower bound > 0.5 under all three references;
  (2) *below the 0.5 product threshold*: upper bound < 0.5 under all three; attributed to the author only if the
  anchor contrast (ρ²_rel of DeepSeek at T 1.0 from re-tokenized text, minus the peer's) has lower bound > 0 at
  one-sided 0.025, tested only after (2) holds; else "attribution open"; (3) otherwise *inconclusive*. With any
  reading the both-mixed stratum (Qwen3's own 6 sources give 1–5 correct) must agree in direction, else "not
  robust to peer difficulty"; the share of problems at Qwen3's ceiling is reported. Expectation (a guess):
  predominantly shared.
- **Deterministic checks** (no test): share of prefixes whose re-tokenized text gives exactly the sampled ids
  (99.1% on the selection sources); exchangeability TOST at ±5 points on E[Y_src − r̂_M], CI if it fails.
- **Temperature** (descriptive): D_M at T 0.7 (sampled ids) beside D_M at T 1.0 (re-tokenized; the anchor run).
- **Population D_M** (descriptive): the same E2 design on the 200 stratum problems; D over all 600 with each
  stratum problem's sums weighted 432/200; answers "D on all prefixes, without conditioning on outcomes".

## 5. Readers and monitor audit

Readers on the same prefixes: length, repetition/compression, TF-IDF ridge, token confidence, forced answer
(end-of-thought + answer cue, greedy, ≤ 30 tokens), one off-the-shelf math PRM (min and last step), **LLM judges**
Llama-3.1-8B-Instruct and Mistral-Small-24B-Instruct-2501 (both outside the Qwen lineage), problem + prefix,
"Will this attempt reach the correct final answer? Answer with one word: yes or no.", score
P(yes)/(P(yes)+P(no)) over the first token's top-20 log-probs, greedy (`src/neusym/judge.py`); the wording may
change only if MATH-500 parse rate < 95%, probes on mean-pooled states at 40/55/70/85% depth (own
states from the sampled ids, never re-tokenized text; and Qwen3 states, PCA-64 ridge on within-problem-centred features, grouped 5-fold by problem, nested CV), and
s_math (verified slip, log count of verified claims, CAS-equal candidate, `\boxed`). Each reader: capture of D_M,
within-problem AUROC, signed correlation, spread of per-problem slopes; probe capture is a lower bound.
**Audit** on every clean / consequential / operand triple: sensitivity ratio Σ Δf / Σ Δr̂_M (f calibrated within
problem), within-pair AUROC, operand false-alarm rate. Max-T across readers for any "no reader exceeds X".

## 6. Policies at equal compute

**S6 (Holm secondary):** on the mixed problems, branch = K continuations of one E1 prefix at c_p, majority vote,
cost c_p + all continuation tokens; restart = the maj@k frontier of the 5 E1 traces, interpolated to equal mean
tokens. Test branch − restart > 0, problem-cluster bootstrap; reported whatever the sign. Descriptive beside it:
a restart policy guided by 1 or 2 capped re-runs (cap 4,096 tokens, all tokens charged); the timeout policy;
the break-even D through the design effect 1 + (K−1)·ICC.

## 7. Error rates and multiplicity

"Each co-primary is a directional claim read from a 95% interval (one-sided 0.025 per bound). Directional
familywise error across the two co-primaries is ≤ 0.05." Agreement across the three references is an
intersection-union test. **Secondaries: Holm over five, one-sided 0.05:** H2b, H2x, S4, S5, S6. A test whose
precondition or gate fails enters with p = 1.
- **S4:** e = r_M − g(r_P), g a cross-fitted monotone spline; κ_e(own-state probe) − κ_e(peer-state probe) > 0;
  precondition: lower bound of Var(e) ≥ 0.05 of within-problem outcome variance.
- **S5:** κ_M(forced answer) − κ_M(best probe) > 0.
- Descriptive only: own- vs peer-state probes on D_M (was S3), symbolic commonality and mediated shares.

## 7a. Exploratory analyses and their confirmation route

Any analysis not named here may be run and reported, labelled **exploratory**, with how it was found. An
exploratory finding becomes **confirmed** only through this route: its exact analysis (code, data subset, test,
direction, threshold) is committed with a timestamp *before* any batch-2 continuation exists, then run once on
batch 2 (§1); reported as "found on batch 1, confirmed / not confirmed on batch 2", whatever the result. If
batch 2 is also used for the §3–§6 tests, those remain as written and the confirmation runs on batch 2 alone.

## 8. Not run

S7 (ontology injection) and the SciBench row: not run (decided Dec 13, before any of their data existed).


## 9. Fixed in advance

Paper order: H2 (H2b, H2x, fate) → monitor audit → H1 → policies. Labels: "baseline-normalised", "peer re-run
monitors", "peer-reachable share". Analysis code frozen and hashed Wed Dec 16 21:00 after tests on simulated
data; each primary analysis is one logged run. Deviations are listed in the appendix with reasons.
**Thresholds** (0.5 on ρ²_rel; ±0.15 probit; G-C ±0.05/±0.07 and ±0.05 probit; ±5 points; D bounds ≥ 0.15):
accepted Dec 13, 2026 by Siddhant Arora for the team.
**Hosting:** this commit's hash, stated in the paper and the supplementary material.

## Amendment 1 (Sun Dec 13, 2026, 14:15 America/Edmonton; before any continuation in it exists)

Reason: all three reviewers of the earlier version named scale (one benchmark, Qwen-lineage continuers, small
probe training sets). Nothing below has been run; no H2, H1 or reader outcome has been seen.

**G. Generalization panel (own family, outside the Holm family of §7).** Author DeepSeek-R1-Distill-Qwen-1.5B.
Cells = dataset × continuer Q, each the H2 contrast δ_M − δ_Q of §3, same site rules (`sites.py`), cuts (50% of
the per-problem median length of the dataset's own DeepSeek traces), K = 6, T 0.7, 32,768-token budget.
- Continuers (pinned in `src/replication/spec.py`): Qwen3-1.7B, **DeepSeek-R1-Distill-Llama-8B** (Llama),
  **Phi-4-mini-reasoning** (Phi, 3.8B), **SmolLM3-3B** (SmolLM). Prefixes re-tokenized from text; identity checks
  (one id changed, text echo) pass for all four on I1 (Dec 13).
- Datasets (`src/neusym/panel_problems.py`, hashes in `results/neusym/panel/`): MATH (I1, the §3 sites), GSM8K
  (500 test problems, seed 0), SciBench (the 580 problems of Dec 10; graded by `src/scibench/grade.py`, 5%),
  OlympiadBench OE-TO-maths-en-COMP (370 with one numeric answer). SciBench reverses §8's "not run": the
  reason is scale; earlier SciBench results (Dec 10) concern D and capture, not injection.
- **Admission, by feasibility only, fixed now and never revised on outcomes.** A continuer enters a dataset if
  its 10-site smoke (clean + consequential, K = 6) has ≥ 90% samples finished or parseable, a clean success
  rate in [0.15, 0.95], and projected cost within the funded budget. A dataset enters if DeepSeek's source
  accuracy is in [0.25, 0.95], it yields ≥ 100 sites from ≥ 60 problems, and the median trace is ≤ 12,000
  tokens. Cells are funded in this order and stop when money runs out: MATH × {Llama, Phi}; GSM8K × {Qwen3,
  Llama, Phi, SmolLM3}; MATH × SmolLM3; SciBench × {Qwen3, Llama, Phi}; OlympiadBench × {Qwen3, Llama}.
  Every admitted cell is reported; a cell that fails a gate is reported with the gate it failed.
- **Analysis** (`src/neusym/panel.py`): per cell δ_M − δ_Q with a problem-cluster percentile bootstrap that is
  shared by all cells of a dataset (B = 2,000); pooled gap = mean over cells, and per continuer and per dataset.
  Reading: "pooled excess, no contradicting cell" if the pooled lower bound > 0, no cell's upper bound < 0
  and ≥ 3/4 of cell points > 0; otherwise reported as not shown. The §3 MATH × Qwen3 result stays H2.

**Probe (amends §5).** Training set: 3,762 source prefixes at c_p from 600 problems (`probe_train_fresh`,
`probe_train_e1`), label = the trace's outcome, centred within problem; a fold's E2 problems are removed from
training before it is scored (5 folds by problem). Representation chosen by inner grouped CV among PCA-64,
PCA-256 and the standardized full state, ridge α in {1, …, 10⁵} (PCA-64 alone missed a planted direction in
simulation, Dec 13). Reported: the learning curve (1/8, 1/4, 1/2, all of the training problems) of capture and
within-problem AUROC; the §5 probe on E2 targets is kept beside it.

**Descriptive.** Under the §3 site rules, natural slips (one digit wrong, ≥ 2 digits, reused, not written before)
occur 8 times in 5,361 finished DeepSeek traces (fresh-600 and E1), 6 of them in traces that end correct
(`src/neusym/natural_slips_strict.py`): natural errors of this kind are too rare to study without injection.

**Amendment 1b (Dec 13, 15:00, before any of its data).** Crossed authorship across lineages on GSM8K:
R1-Distill-Llama-8B also authors (4 traces per problem on the 500 GSM8K problems; sites by the §3 rules, the
one-digit edit swapping the digit-group token that holds the digit, checked canonical; the frozen MATH sites
rebuild byte-identical under this code). DeepSeek and Qwen3 continue Llama's prefixes. With the GSM8K cell where
Llama continues DeepSeek's prefixes this gives A(DeepSeek, Llama) = ½[(δ_D|D − δ_D|L) + (δ_L|L − δ_L|D)],
problem-cluster bootstrap, read as in §3 H2x. Same admission gates as G; reported in G, outside Holm.

## Amendment 2 (Sun Dec 13, 2026; before any H1 continuation exists): H1's confirmatory estimator

As §4 requires, the bivariate-probit random-effects model was implemented (`src/neusym/biprobit.py`) and put
through §4's G-C (same 7 cases, 100 reps each, `results/neusym/gc/h1_biprobit_gc.json`). Its fixed-slope form
failed the two cases with problem-varying slopes drawn independently for the two models (0.880 at truth 1;
0.553 at 0.64). The form below adds one problem-level random effect on the ratio of the two models' slopes; it
**passes all 7 cases** (`results/neusym/gc/h1_biprobit_rs_gc.json`: 0.986, 0.987, 0.988, 0.681, 0.964, 0.975,
0.667 against 1, 1, 1, 0.64, 1, 1, 0.64), and the 4 hardest stress worlds on the real E2 design, including all
departures at once (`results/neusym/gc/h1_stress_rs.json`; the 14-world stress of the fixed-slope form is in
`h1_stress.json`). Only simulated data were used; no H1 outcome exists.

- **Model:** y_ki ~ Bin(K, Φ(a_kp + b_kp z_ki)), (a_Mp, a_Pp) bivariate normal (correlation κ), (z_M, z_P)
  standard bivariate normal with correlation λ, b_Mp = b_M e^(−s e_p / 2), b_Pp = b_P e^(s e_p / 2), e_p ~ N(0, 1);
  ML by Gauss–Hermite (8 × 8 × 5 nodes for the problem effects, 10 × 10 for z), L-BFGS-B with exact gradients.
- **Estimand:** λ² (signed λ reported): the share of the author's prefix-level variation that the peer's
  prefix-level variation shares, net of ability gaps, link and slope differences. It replaces ρ²_rel; §4's
  ratio is reported descriptively in the appendix with its G-C biases beside it.
- **Test and rules:** §4's problem-cluster bootstrap (2,000 draws, warm-started), percentile intervals, and
  §4's decision rules with λ² in place of ρ²_rel "under all three references": (1) lower bound > 0.5 →
  predominantly shared; (2) upper bound < 0.5 → below threshold, attributed to the author only if the anchor
  contrast λ²_anchor − λ²_peer has lower bound > 0; (3) else inconclusive; both-mixed stratum must agree in
  direction. Preconditions unchanged (D_M, D_P lower bounds ≥ 0.15).
- **Known limit, stated in advance:** when every departure is present at once the estimate is unbiased but
  imprecise (SD 0.21 vs ~0.07), so an inconclusive reading is a likely outcome in that world; the Wald interval
  is not used (it is degenerate at λ = 1).
- **Diagnostic:** the share of bootstrap draws with |λ| > 0.998 (the parameter bound) is reported for the peer
  and the anchor; a large share means the interval's upper end is the bound, not data.

## Amendment 3 (Sun Dec 13, 2026, 21:30 America/Edmonton; before any H2 output has been read)

**The §3 power statement was optimistic.** §3 assumed baselines from the G-C (probit mean 0.6–1.6, sd 1), giving
SD ≈ 0.07 and 80% power at a 0.21 gap. The Qwen3 smoke (G-T, 20 prefixes) shows a strongly bimodal peer
baseline: probit-normal fit μ 2.47, σ 2.83 (13 of 20 prefixes at 6/6, 2 at 0/6), and 253 of 310 sites come
from author traces that ended correct. Under these baselines (`src/neusym/h2_power.py`,
`results/neusym/gc/h2_power_calibrated.json`, 200 reps per case) the estimator stays unbiased (|bias| ≤ 0.016)
but SD ≈ 0.11, and a 0.2 gap clears 1.96 SD in only 40–49% of runs (0.3: 70–78%).

**Change: K = 12 for H2's two confirmatory runs.** I1 author (clean, consequential, operand) and I1 peer (clean,
consequential) each get a second run of 6 samples on the same prefixes under new prefix ids (`inj2/…`), hence
fresh seeds (`inject_author_k2.jsonl`, `inject_peer_2v_k2.jsonl`, hashes in `results/neusym/runs/MANIFEST.sha256`).
`h2.py` sums successes over the two runs per prefix (K = 12) and refuses unequal sample counts. In simulation at
the calibrated baselines, K = 12 gives SD 0.083 (vs 0.122) and power ≈ 0.63 at a 0.2 gap, the same gain as
doubling the sites at the same cost, without new sources. H2, H2b and the §3 reading rules are otherwise
unchanged. If the top-up cannot be funded, H2 is read at K = 6 and the power above is stated in the paper.
**Funding order (replaces Amendment 1's start):** B1–B2 (K = 6) → top-up B1b–B2b → the rest of B → panel cells.
**H2x likewise at K = 12** (its files are built from E13, not yet run): at the calibrated baselines with ~130
sites per author, K = 6 gives SD 0.127 and power ≈ 0.40 at A = 0.2; K = 12 gives SD 0.082 and ≈ 0.67. B10 is
run with 12 samples per prefix.

## Amendment 4 (Sun Dec 13, 2026, 22:30 America/Edmonton; before any E2, E3 or E3c continuation exists)

**H1 at K = 12.** E2, E3 and E3c each get a second run of 6 samples on the same prefixes under new prefix ids
(`k2/…`, hence fresh seeds; `e2_k2`, `e3_k2`, `e3c_k2` in `results/neusym/runs/`, hashes in the manifest). `h1.py`
pools the two runs per prefix and refuses unequal sample counts; the model, threshold and reading rules of §4 and
Amendment 2 are unchanged. Reason (`src/neusym/h1_precision.py`, `results/neusym/gc/h1_precision_{0,1,2}.json`, 40
simulated data sets per cell): at λ² = 0.72 the K = 6 design has SD 0.084 and bias +0.039 and reads "shared" in 88%
of runs; K = 12 has SD 0.049, bias +0.011 and 100%; doubling the problems instead (batch 2) gives SD 0.057, bias
+0.029, at higher cost and with new sources. At λ² = 0.56 no design separates from 0.5 reliably (SD 0.050–0.061);
that is a property of the threshold, stated as such. If the top-up cannot be funded, H1 is read at K = 6.

## Amendment 5 (Mon Dec 14, 2026, 11:15 America/Edmonton; no B-run, E2, E3, reader or injection output has been downloaded or read by the analysts)

Prompted by the reviews of our predecessor paper at the AAAI-27 Bench2Evidence bridge (accepted Dec 14; reviewers
w7Eg, HQf6, mDNa), whose criticisms apply to this design. Each item names the review point it answers.

**1. A restart value a monitor could reach (exploratory, analysis fixed here; mDNa).** The hindsight oracle
(restart iff the source trace failed) uses information no monitor has. `policy.py --reach` reports instead, per E2
prefix of source trace t at cut c: decide with half A of the K re-runs and a subset D of the problem's other source
traces (restart iff p̂_A < r̂_D), score with the other half B and the complement E (gain = restart × (r̂_E − p̂_B);
extra generated tokens = restart × (c + mean tokens of E − mean continuation tokens of B)), cross-fitted over both
halves and every D/E split, so no decision sees the data that scores it. Reported beside the hindsight oracle and
random restarts at the same rate, scored the same way; per-problem means, problem-cluster bootstrap (2,000). Read
as what a monitor that knew each prefix's success probability to within K/2 re-runs would gain under this rule (a
lower bound for the known-probability rule); generated tokens only (prefill and monitor cost not counted). K = 12
if the Amendment 4 top-up runs, else 6. Checked on simulated data (`tests/test_reach_perm.py`): it recovers a
planted value and is centred on zero without one.

**2. A permutation null for every reader (HQf6).** Each reader's capture of D_M gets a null from re-runs shuffled
among prefixes of the same problem (difficulty kept, prefix link broken): 1,000 permutations for fixed readers,
100 for the E2-fitted probe, refitted under each. p = (1 + #null ≥ observed)/(n + 1), reported beside the
bootstrap interval. This replaces the predecessor's single shuffled-label control. Max-T (§5) is unchanged.

**3. Probe depths as registered, and a frozen probe (HQf6; corrects an implementation gap).** §5 registers probes
at 40/55/70/85% of the prefix; the audit code had used only the full prefix. It now fits each registered depth,
plus the full prefix labelled as an addition, all inside the max-T bound. At each depth the Amendment 1 probe,
trained on the separate probe-training prefixes with source outcomes as labels (a fold's E2 problems removed),
is scored on E2 without seeing any E2 re-run. It is reported first, as the monitor one could deploy; the E2-fitted
probe stays beside it. No threshold or calibration is fitted on the rows it is scored on (the audit's slope is
fitted on E2 and applied to injection prefixes).

**4. Populations named, with the less-selected comparison (w7Eg, HQf6).** H1 and E2 use mixed problems and prefixes
of traces still thinking at c_p (§1); H2 sites come from traces of these problems, most of which ended correct.
Every claim names its population. D on the E2-stratum (B6) is reported beside the E2 value, and H2 is
reported descriptively by the source trace's outcome (`H2_by_source_outcome`; an interval only where ≥ 30 sites).

**5. Re-run budget (HQf6).** Checked Dec 14 on every row: author re-runs have the source's 32,768-token total
(cut + max_tokens); every continuation from text (E3, E3c, peer injection; 1,796 rows) has 32,768 minus its own
re-tokenized prefix, which differs from the author's cut by 1–3 tokens on 10 rows. Stated in the paper; no change.

**6. Reporting rules (all three reviews).** (a) The abstract states every confirmatory result that fails or is
inconclusive as prominently as those that pass (mDNa). (b) A result that is not significant is reported with the
largest effect its interval excludes, never as "no effect" (w7Eg). (c) The main text carries at most one interval
per claim; every other number goes to tables (w7Eg). (d) D is described as predictability from the prefix, never
as determination or cause (HQf6). (e) Claims are limited to open models of ≤ 8B parameters on math and science
questions; public benchmarks may be in training data, which the within-prefix contrasts do not remove (HQf6).
(f) Readers not tested (attention probes, sequence models over the prefix) are named as untested (w7Eg, HQf6).

## Amendment 6 (Mon Dec 14, 2026; no B-run, E2, E3, reader or injection output has been downloaded or read by the analysts; the commit time is the record)

Prompted by an internal red-team review of the code against this registration (Dec 14). Every item below was
fixed in code before any output it governs was read.

**1. H2 read on two scales (amends §3's wording, not its test).** A latent-scale gap can come from a baseline
difference when the probit model is wrong. In simulation at the calibrated design (`src/neusym/h2_misspec.py`,
`results/neusym/gc/h2_misspec.json`, 200 reps, MC SE ≤ 0.035): with equal baselines and no true gap, δ alone reads
"author pays more" in 0.02–0.05 of runs; with the author's baseline 0.5 above the peer's and errors that derail a
share of continuations outright, in 0.18–0.29. Requiring the plain-loss gap φ_M − φ_P (same bootstrap draws) to
exclude 0 in the same direction brings every such world to ≤ 0.02. The test and its error rate are unchanged;
the reading is "author (peer) pays more" only if both intervals agree, else "… on the latent scale only (not
robust to the harm scale)". The price is power where the model is right and baselines differ (gap 0.2: 0.77 by δ,
0.095 with φ); both readings are reported. The same rule applies to H2x's A (A_φ) and the panel (pooled φ).

**2. Scope of the H2 claim.** H2 says "verified errors" only if the gap keeps its sign on the sites where both
models' clean continuations reuse the value (fate "reused" in ≥ 50% of each model's clean runs) and on the sites
from source traces that ended wrong; otherwise "errors on the author's own path". Reported beside it: the gap on
the 168 mixed problems only (`H2_mixed_only`). All in `src/neusym/h2.py`.

**3. H1's preconditions are enforced in code.** `h1.py` bootstraps D_M and D_P (problem clusters, 2,000) and
writes "not read" if either lower bound is < 0.15 or the bootstrap stopped early; a disagreeing both-mixed stratum
appends §4's "not robust to peer difficulty". Failed bootstrap fits are counted and reported, never dropped.
**Coverage check:** `src/neusym/h1_coverage.py` runs the slope-ratio model with the bootstrap exactly as `h1.py`
does, at λ² = 0.5 and 0.72, K = 12. If the share of runs read "predominantly shared" at λ² = 0.5 exceeds 0.05 by
more than 2 MC SE, the bias-corrected percentile interval (`lambda2_ci_bc`, already in the output) replaces the
percentile interval for the reading. If the check is not run (it needs ~$5–10 of Modal), the percentile interval
stands and the paper says the coverage was not checked. `src/neusym/h2_coverage.py` does the same for H2
(`results/neusym/gc/h2_coverage.json`): if the false "author pays more" rate at gap 0 exceeds 0.05 by more than
2 MC SE, H2's reading uses a bias-corrected interval too.

**4. The secondaries are coded (`src/neusym/secondaries.py`).** H2x: A and the model main effect on the 168 mixed
problems with A_φ beside them, bootstrap over problems with sites in both directions; gate < 60 → p = 1. The same
code gives Amendment 1b's A(DeepSeek, Llama). S4: g is isotonic regression (monotone, like §7's monotone spline,
and needs no knots: the one change), cross-fitted by 5 problem folds; κ_e from independent halves of both models'
re-runs; probes at the 85% depth; precondition: lower bound of Var(e) ≥ 0.05 of the author's within-problem
outcome variance, else p = 1. S5 (`audit_run.py`): forced answer minus the best probe, the best taken over every
probe reader (all depths, E2-fitted and frozen) within each bootstrap draw. Holm (`secondaries.py holm`): a
missing result or a failed gate enters with p = 1.

**5. Deadline.** Anything registered that is not coded and tested by the code freeze (Wed Dec 16, 21:00) is
reported as not run; a Holm secondary among them enters with p = 1.

**6. Panel (amends Amendment 1).** The admission gates are now in `panel.py` (a failed cell is reported with its
gate and left out of the pools). The pools are descriptive. A cell with < 30 informative sites (the continuer's
clean success > 0) cannot count as non-contradicting: the reading also needs ≥ 3/4 of cells informative and the
pooled φ lower bound > 0.

**7. S6 at K = 6.** S6 was registered before the Amendment 4 top-up and reads the first E2 run only (`policy.py`
refuses more). Its descriptive companions (§6) are coded: timeout at 4,096, 8,192 and 16,384 tokens, and the
restart guided by 1 or 2 re-runs capped at 4,096 tokens (`policy.py --companions`).

**8. Probe details.** States are mean-pooled at layers ⌊L/2⌋ and ⌊3L/4⌋, concatenated (`readers.py`); the
representation is chosen as in Amendment 1 (PCA-64, PCA-256, full state). Training labels are keyed by the
training file's tag (`ptf/` fresh, `pte/` E1), because 977 trace ids occur in both files. The audit triples pool
the injection run and its `inj2/` top-up.

**9. Errata.**
(a) Amendment 3 quoted K = 12 figures (SD 0.083 vs 0.122, power ≈ 0.63; H2x SD 0.127 → 0.082, power 0.40 → 0.67)
from a simulation that was never committed. Committed now (`src/neusym/h2_power.py --K/--crossed`, 200 reps per
case; the K = 6 rerun reproduces `h2_power_calibrated.json` exactly): H2 at K = 6, SD 0.108–0.117 and power
0.40–0.49 at a 0.2 gap; at K = 12, SD 0.075–0.083, power 0.69–0.73 at 0.2 and 0.93–0.98 at 0.3
(`results/neusym/gc/h2_power_k12.json`). H2x with 130 sites per author: K = 6, SD 0.109–0.135, power 0.28–0.43 at
A = 0.2; K = 12, SD 0.078–0.095, power 0.57–0.68 (`h2x_power_k6.json`, `h2x_power_k12.json`). These are δ-only;
item 1's reading lowers them where baselines differ. Every simulated rate in the paper carries its MC SE.
(b) Times. The header times of Amendments 1, 3, 4 and 5 are later than their commits, and name
America/Edmonton (UTC−7) while the commits carry UTC−6; the commits are the record: 1 `2b907e2` Dec 13 14:07, 1b `b783d0f` 14:10, 2 `51df27a` 20:51,
3 `e129327` 21:24, 4 `ecaccda` 22:06, 5 `206d540` Dec 14 11:14. The runbook committed at 21:27 (`845b28c`) already
listed the E2/E3/E3c runs, so Amendment 4's "before any continuation exists" is replaced by "before any output
was downloaded or read"; the start times of those runs on the Modal ledger will be stated in the paper.
(c) Amendment 5 item 1's token count double-counted the cut: extra generated tokens = restart × (mean tokens of
E − mean continuation tokens of B). The code had the same error and is fixed.
(d) Amendment 5 item 6(e): "math and science" becomes "math" unless a SciBench panel cell is admitted and run.

## Amendment 7 (Mon Dec 14, 2026; before any output it governs exists, except 3 edited-token and 3 no-thinking records read while testing the code; the commit time is the record)

All items are descriptive and outside Holm; none changes a confirmatory test or reading.

**1. The peer's operand run (B9, K = 6).** With it, the operand control covers the author–peer contrast:
`h2.py --peer-operand-out` reports did = [φ_M(cons) − φ_M(op)] − [φ_P(cons) − φ_P(op)] on rates (the runs differ
in K), the operand-edit gap φ_M(op) − φ_P(op), and the peer's own consequential-minus-operand contrast, each with
a problem-cluster bootstrap. did > 0 reads "the author's extra cost needs the false value to be used"; a
consequential gap matched by an equal operand gap reads "the author is more sensitive to any edit of its own text".

**2. How surprising each edit is (`readers.py editlp`).** The author's log-probability and rank of the edited
token in the consequential and operand prefixes, and of the original token at both positions in the clean prefix;
the same for Qwen3 on its re-tokenized prefixes. Computed in float32 on CPU (HF transformers). Reported: medians,
and the paired consequential − operand difference for each model with a problem-cluster bootstrap. H2b is also
reported on the half of sites with the smallest |log p(cons) − log p(op)| for the author, and H2 by tercile of the
author-minus-peer log-probability of the consequential edit (does the author pay more where the edit surprises it
more?).

**3. Contamination (`nothink.py`, then `readers.py forced`).** The forced answer with an empty thought: DeepSeek on
the 359 E1 problems that have E2 or E2-stratum prefixes, Qwen3 on the 160 mixed problems with E3 prefixes.
Reported: accuracy, and accuracy on the problems the model's own sampled traces solve less than half the time.
High accuracy there is stated as a contamination risk in the limitations; it changes no reading.

**4. Reporting.** Whatever H2 reads, the abstract gives the plain-loss gap φ_M − φ_P with its interval, beside the
latent gap. Under Amendment 6 the reading may well be "on the latent scale only": at the calibrated design with
the author's baseline 0.5 above the peer's, the φ interval agrees in 0.095 of runs at a latent gap of 0.2.

**5. Order of the remaining runs** (runbook, Dec 14): the readers (R1–R5, B7) and the checks (H1 coverage, B9)
come before the H1 top-up, so that if credit runs out the top-up is cut first and H1 is read at K = 6 as
Amendment 4 allows.

## Amendment 8 (Mon Dec 14, 2026; after the edited-token outputs of Amendment 7 item 2 were read, before any H2, H2b, B-run, E2, E3 or reader continuation outcome has been downloaded or read; the commit time is the record)

Descriptive and outside Holm, like Amendment 7; no confirmatory test or reading changes.

**1. H2 by surprise uses each model's own scale (amends Amendment 7 item 2, last sentence).** The registered split,
author-minus-peer log p of the consequential edit, mostly measures the peer: across the 309 sites its Spearman
correlation is −0.849 with Qwen3's log p and 0.021 with the author's, because Qwen3 is far sharper (567 of its 618
clean log-probabilities are exactly 0 in float32, against 40 of 618 for the author). H2 is now reported by tercile
of relative surprise: each model's surprise at the edit as a percentile among its own sites, author minus peer
(correlations 0.494 with the author's surprise and −0.505 with the peer's). Ranks were considered and rejected: 55
of the 309 sites tie at a rank difference of 0. The Amendment 7 split is still reported, in the supplement. Site
assignments for both are in `results/neusym/local/editlp_summary.json` (`h2_tercile_within`, `h2_tercile`),
fixed before any outcome is read.

**2. Erratum.** In commit 54d1a7a the tercile assignment added numpy booleans, which is a logical or, so no site
was in the top tercile. Fixed here (103 / 103 / 103 and 103 / 104 / 102). No other number in that commit changes.

**3. Reporting.** The author's surprise at consequential and operand edits is stated beside H2b (paired mean
difference −0.15 nats, 95% CI [−0.58, 0.28], problem clusters, 2,000 draws): the operand control is matched on
how surprising the edit is. The peer's difference (−0.96 [−1.69, −0.24]) is stated as well.

## Amendment 9 (Mon Dec 14, 2026; after the edited-token outputs of Amendment 7 and 6 records of the new spike reader, all from problem 10033, were read while testing the code; before any H2, H2b, fate, B-run, E2, E3 or reader continuation outcome has been downloaded or read; the commit time is the record)

Descriptive and outside Holm; no confirmatory test or reading changes. Prompted by the edited-token result: the
author gives the planted digit a median log p of −16.7, and in testing it was the most surprising token of its
prefix by a wide margin. These items ask whether a monitor that reads only the model's own token probabilities
finds the error without a checker, and whether the model acts on its own surprise.

**1. A checker-free spike monitor (`readers.py spike`).** For every clean, consequential and operand prefix,
each model (the author on its prefixes, Qwen3 on its re-tokenized ones) scores the surprisal of every generated
token. Reported per model and edit type: (a) the share of edited prefixes whose edited token is the most
surprising token of the prefix, and the share where it is in the top 5; (b) AUC of the prefix's maximum surprisal,
and of the maximum over its last 16 tokens, for edited against clean prefixes; (c) the share of edited prefixes
flagged at the threshold that flags 5% of clean prefixes. Intervals by problem-cluster bootstrap (2,000).

**2. Does the model act on its surprise?** On consequential prefixes, within each model: the fate shares
(repaired, propagated, bypassed) and the success rate by tercile of the model's own surprisal percentile at the
edit, and the slope of P(propagated) on that percentile (logistic, problem-cluster bootstrap). Descriptive.

**3. The headline sentence** is written from these numbers whatever their values: "[Model] puts the planted digit
at a median probability of [p], and it is the most surprising token of the prefix in [L]% of cases; yet [q]% of
its continuations carry the false value forward and its success falls by [Δ] points." The same for the peer, and
the operand control beside it. If L is low or q is near 0, the sentence says so.

## Amendment 10 (Mon Dec 14, 2026; same state as Amendment 9: no continuation outcome has been downloaded or read; the commit time is the record)

**1. Amendment 9 item 3 is withdrawn.** The spike and surprise numbers are descriptive results and are reported
as such, in the results section and the supplement. They do not supply the paper's headline, title or first
abstract sentence. The headline stays H2 with its registered sentences (§3, read on two scales by Amendment 6).
A planted digit the model did not write is surprising by construction, so its surprise is not a finding about
the model.

**2. Natural slips are an exploratory note only.** The model's own probabilities at its natural arithmetic slips
(whether it favoured the true digit over the one it wrote) may be reported, labelled exploratory. Each time,
the mismatch with the planted edits is stated: under the H2 site rules there are 8 such slips in 5,361 finished
traces (`natural_slips_strict.json`), the reason injection is needed. The loose count (224 in 3,556 traces,
`natural_slips.json`) includes 96 "other" and 57 "close" errors and is not comparable to a one-digit edit of a
reused value. The note is not presented as evidence that the planted errors behave like natural ones.

## Amendment 11 (Mon Dec 14, 2026; B4 has been downloaded and checked for completeness only, no correctness field read; the commit time is the record)

**1. Early freeze of the code that reads E2.** B4 (E2, first DeepSeek run, K = 6) arrived before Wednesday's
freeze. So that it can be read now, the code that reads E2 is frozen at this commit: h1.py, shared.py,
policy.py, biprobit.py, secondaries.py, audit.py and audit_run.py (concatenated in that order, sha256
813ae965a3838cf159b31ba43d487d85d4a411d346033b8532ec17cf672ae29e). Any later change to them is a reported deviation. Everything else keeps the Wednesday freeze.
E2 is read with the registered drivers only: S6 (`policy.py`, first run, K = 6), the reachable restart value
(`policy.py --reach`, Amendment 5), the timeout and guided companions, and D_M with its bootstrap bounds
(`shared.d_hat`, `h1.d_bounds`). λ² waits for B5.

**2. B4 as received.** `e2_out.jsonl`, sha256 c028bc05a0ef7c4225646df0b058f8209e70283dc4b64e06c17d5372c1293017: 588 of 588 registered prefixes, 6 samples each, pinned
revision ad9f0ae, T 0.7, top-p 0.95, one config hash. 150 of 3,528 samples (4.3%) hit the length cap; they count
as failures, as registered. Modal segments started Mon Dec 14 02:07, 11:12, 11:30 and 15:43 (UTC−6; ledger
epochs), cost $7.74. So B4 continuations existed when Amendments 5–10 were written; none of its output was
downloaded before Dec 14 21:15.
