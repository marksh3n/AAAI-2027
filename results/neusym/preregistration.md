# Pre-registration: verified-error injection and peer-reachable share on reasoning prefixes

**Status: DRAFT, not yet frozen.** Freeze = the commit that removes this line; its hash is recorded in the
submission. Items marked **[DECIDE]** need a team decision before the freeze; nothing else is open.

**What has been seen before this file.** Outcomes of the fresh-600 *selection sources* (6 DeepSeek traces per
problem, `data/fresh/sources.jsonl`, sha256 `8d3aeba2…0110872`), used only to choose problems and cuts.
Counts of eligible injection sites in those selection sources (`results/neusym/sites_dev_selection_sources.json`),
used only to size the design; no edited prefix has been continued. Earlier exploratory work on MATH-500 (an
earlier cohort rule) informs the expectations below and is not part of any test. No new trace (E1), re-run,
transplant continuation or injection continuation exists on the problems below.

## 1. Problems, cuts and prefixes

- **Lists** (`results/neusym/problems.json`, produced by `src/neusym/cuts.py`): *mixed* = the 168 fresh-600
  problems with 1–5 of 6 selection sources correct (sha256 `143bed1e…d0d78d6f`); *stratum* = 65 problems drawn
  from the 432 non-mixed by `random.Random(0).sample` over ids sorted as integers (sha256 `cf5e0937…132acfe`),
  used **only** as H2 site sources, unweighted, with a mixed-only stratum reported. **[DECIDE]** stratum size:
  the selection-source yield (§3) suggests ~65 more stratum problems are needed to reach 150 site problems.
- **Batch 2** (P1, residual money only): the next 600 problems of the same seed-0 shuffle that produced
  fresh-600 (`src/replication/fresh_problems.py --skip 600`; MATH levels 3–5 test, in neither MATH-500 nor
  fresh-600; `results/neusym/batch2_problems.jsonl`, sha256 `ba9f0659…4f613e6a`). Its own 6 selection sources
  and the rules above define its mixed problems and cuts. The analysis set is the union with the 168, batch-2
  problems in list order, those completed by the Sat Dec 19 23:59 cutoff; n reported.
- **Cut** c_p = 50% of the problem's selection-source median length, rounded to the nearest 256 tokens, at
  least 512; 40% if fewer than half of all selection sources are alive at their c_p. A trace is *alive* at c if
  it has generated more than c tokens and its first c ids hold no `</think>`. Observed: 91.7% alive at 50%, so
  50% applies; c_p median 3,712 (mixed) and 1,024 (stratum) tokens, range 512–14,848. Values in
  `results/neusym/cuts.csv` (sha256 `e8b79ac8…81176e54`).
- **Prefixes.** 5 new DeepSeek traces per selected problem, sampled ids stored. A prefix is a new trace alive at
  c_p; up to 4 per problem by seeded draw; problems with ≥ 2 alive prefixes enter H1. Selection sources are never
  used as prefixes, outcomes or restart pools.

## 2. Models, sampling, outcome

- Author M: DeepSeek-R1-Distill-Qwen-1.5B. Peer P: Qwen3-1.7B, thinking mode. Second continuer Q (descriptive):
  R1-Distill-Llama-8B; SmolLM3-3B if its smoke fails; otherwise dropped and the lineage limit stated.
  **F1:** if the Qwen3 smoke (20 MATH-500 prefixes) fails any of: echo check; ≥ 95% of continuations parseable
  or at the cap; $/M ≤ 0.75; projected E3 ≤ $25; mean r_P ≤ 0.95, then R1-Distill-Llama-8B is P for H1 and H2.
- All models T 0.7, top-p 0.95 (Qwen3's card recommends 0.6 for thinking; stated in the paper). M continues
  from the stored ids; P and Q read the decoded prefix, re-tokenized, inside their own chat template with the
  same instruction line. Cap per model in its own tokens: 32,768 − (prompt + prefix).
- K = 6 continuations per prefix per continuer, distinct seeds, halves 3 + 3. K_P = 8 if the MATH-500 smoke
  gives mean r_P > 0.90 and the budget allows (decided outcome-blind, before E3).
- **Outcome:** correct = ends within the cap and the repo grader matches gold. Cap hits are wrong (the only
  rule). Sensitivity: "finishes" and "correct given finishes".

## 3. H2 (co-primary, reported first): what a verified error costs author and peer

**Sites** (`src/neusym/sites.py`, which applies `src/injection/inject.py`'s `candidates` and `pair_up`
unchanged): a claim "a op b = d" inside `<think>` that `slip_scan` verifies exactly, d an integer of ≥ 2 digits,
written again later in the trace and nowhere before, first reuse ≤ 256 tokens after the edit, edit token in
[128, 16,384]. Added: the claim's line ends before c_p; d is not written again on that line; per trace the last
such claim; at most 2 traces per problem by seeded draw. Positions are the stored sampled ids, so the edit
changes exactly one id; traces that are truncated or lack `</think>` are excluded (population: finished
author traces). The site population is **sites load-bearing in the author's own trace**; the author's and the
peer's reuse rates of d in clean continuations are reported beside it. On the selection sources this rule
gives 219 sites from 131 problems (169 / 97 mixed, 50 / 34 stratum).

**Versions**, all truncated at the end of the consequential claim's line: *clean*; *consequential*: one
non-leading digit of d changed to a value written nowhere in the trace (`make_edit`); *benign*: see §4.

**Estimand δ_M − δ_P.** Per model k, y_skv ~ Binomial(K, Φ(μ_k + u_sk − δ_k·1[v = consequential])),
u_sk ~ N(0, σ²_k), one intercept per site shared by its versions; marginal ML by Gauss–Hermite, 30 nodes.
Problem-cluster bootstrap, 2,000 refits; 95% interval, BCa if |â| < 0.1, else percentile. Logit link as
sensitivity. **Validation (G-C, Wed Dec 16 18:00, simulated data with the observed design):** mean δ̂_M − δ̂_P
within ±0.05 probit of 0 under equal δ with peer intercept gaps 0–1.0, and within 0.05 of 0.20 under a true
difference of 0.20. If it fails, H2 is reported descriptively on φ, labelled as such.

**Decision rules, in this order:** (1) lower bound > 0: "the author pays more for the error, beyond ability";
(2) upper bound < 0: "the peer pays more"; (3) otherwise "no difference detected", interval stated; only if the
interval lies inside ±0.15 probit may the text add "small at most" (descriptive). Expectation (a guess, not a
test): the author pays more.

**Descriptive.** φ_k = 1 − Σ r̂_k(consequential) / Σ r̂_k(clean), called *baseline-normalised*; Δ_k in points;
φ_P/φ_M on a log scale; φ split by whether a and b are written on the edited line (share reported); φ by 1 vs
≥ 2 later verified reuses in the source trace (dose-response, descriptive only).

**Fate tracking (descriptive).** slip_scan on every continuation, both models, all versions: *repaired* (a op b
recomputed to d), *propagated* (d′ reused), *bypassed* (neither), *unclassifiable* (counted). 50 labels are
audited by hand within the 50-site audit.

**Site count gate (G-I, Mon Dec 14 21:00).** ≥ 300 consequential sites from ≥ 150 problems in the E1 traces;
150–299 sites: run all; < 150 sites: H2 descriptive (fallback F3). Identity check passes on every edited
version; injection smoke on 10 MATH-500 sites ≥ 95% parseable, both models, all versions.

## 4. Benign-edit control and H2b — **[DECIDE]**

Purpose: separate the cost of a false *load-bearing* value from the cost of any off-policy one-digit edit.
Planned partner rule: an **earlier** verified claim in the same prefix, same digit count, ≤ 2,048 tokens away,
whose value is written nowhere else, edited the same way; target ≥ 150 paired sites.
**On the selection sources this rule pairs 7 of 219 sites.** Relaxing "nowhere else" to "not written after"
gives 20 of 355 site traces; any once-written integer literal of the same digit count gives 85 of 355. The
rule as planned cannot reach 100 sites. Options for the team (pick one before the freeze):
- (a) **Same-site sham:** for every site, a meaning-preserving one-token edit on the same line (rule fixed
  here), so every site has a control. H2b then tests the cost of a false reused value against an off-policy edit
  of the same position.
- (b) **Unused-literal partner:** an earlier integer literal written exactly once in the trace, same digit
  count, ≤ 2,048 tokens, one-digit edit (~20–25% of sites; H2b flagged low-powered).
- (c) Keep the planned rule; H2b runs on the few pairs available and is reported as underpowered.

**H2b** (Holm secondary): DeepSeek φ_cons − φ_benign > 0, problem-cluster bootstrap, on sites that have a
control. Sensitivity: (φ_cons,M − φ_ben,M) − (φ_cons,P − φ_ben,P), and the same contrast on the latent scale.

## 5. H1 (co-primary, reported second): peer-reachable share of the author's ceiling

On the 168 mixed problems (plus batch 2 if run), prefixes of §1, K = 6 per prefix per model.
- **Corrected D:** D̂ = Σ_p (m_p−1) σ̂²_b / Σ_p (m_p−1)(σ̂²_b + σ̂²_w), σ̂²_b the within-problem split-half
  covariance, σ̂²_w = mean K/(K−1)·r̂(1−r̂) (`determination.total_sums`).
- **Raw statistic:** ρ̂² = T1·T2 / (T3·T4), T1 = Σ S(A_M, A_P), T2 = Σ S(B_M, B_P), T3 = Σ S(A_M, B_M),
  T4 = Σ S(A_P, B_P), S the within-problem sum of products; each product averaged over the 10 balanced 3 + 3
  splits before the ratio. Signed ρ̂ = ½(T1 + T2)/√(T3·T4); negative ρ̂² reported, not truncated. Named the
  *peer-reachable share of the author's ceiling*.
- **Estimand ρ²_rel = ρ̂² / ρ²_ref,bc.** ρ²_ref: the ρ² of a fully shared latent, r_k = F(a_kp + b_k z), for the
  references probit-normal, logit-normal and probit-t₃; a_kp fitted to each problem's mean r̄_kp (add-0.5
  correction), b_k to that model's corrected D_k; moments by Gauss–Hermite. Bias correction
  ρ²_ref,bc = 2ρ²_ref − mean(ρ²_ref*) over 10 datasets simulated from the fitted shared model with the observed
  m_p and K, applied inside every bootstrap draw. Implied λ̄ = √ρ²_rel reported beside each ρ²_rel.
- **Test:** problem-cluster bootstrap, 2,000 draws, references refitted in each; 95% interval, BCa if |â| < 0.1,
  else percentile; Fieller on the raw ratio as sensitivity.
- **Preconditions** (else ρ² reported, not read): lower bounds of D_M and D_P ≥ 0.15; < 1% of draws with T3 ≤ 0
  or T4 ≤ 0; G-C passes: for all three references, |mean ρ̂²_rel,bc − truth| ≤ 0.05 under full sharing (peer
  gaps 0–1.2) and ≤ 0.07 at λ = 0.8, also run with a problem-varying slope (sd 0.4) and a flatter peer
  (D_P ≈ 0.2). If G-C fails, the bivariate-probit random-effects ML is the confirmatory estimator; if that fails
  too, ρ²_rel is descriptive.
- **Decision rules, in this order:** (1) *predominantly shared*: lower bound of ρ²_rel > 0.5 under all three
  references; (2) *below the 0.5 product threshold (implied λ̄ = …)*: upper bound < 0.5 under all three;
  attributed to the author only if the self-anchor contrast (ρ²_rel of DeepSeek at T 1.0 from re-tokenized
  text, minus the peer's) has lower bound > 0 at one-sided 0.025, tested only after rule 2 holds, and Q agrees
  in direction; otherwise "attribution open"; (3) *inconclusive*: otherwise, or if the references disagree.
  With any reading: the both-mixed stratum (problems where Qwen3's own 6 sources give 1–5 correct) must agree in
  direction, else "not robust to peer difficulty"; the share of problems at Qwen3's ceiling is reported.
- Expectation (a guess): ρ²_rel lower bound > 0.5 for Qwen3. Checks: self re-tokenized at T 0.7 on 60 problems
  (tokenization-channel TOST on r_M at ±5 points; ρ̂² ≈ 1); exchangeability TOST at ±5 points on
  E[Y_src − r̂_M] over all alive prefixes, CI reported if it fails.

## 6. Error rates and multiplicity

"Each co-primary is a directional claim read from a 95% interval (one-sided 0.025 per bound). Directional
familywise error across the two co-primaries is ≤ 0.05." Requiring agreement across the three references is an
intersection-union test. **Secondaries: Holm over six**, one registered test each, one-sided 0.05; a test whose
precondition or gate fails enters with p = 1:
- **S3** κ_M(own-state probe) − κ_M(peer-state probe), identical probe specification; test own > peer.
- **S4** on e = r_M − g(r_P), g a cross-fitted monotone spline: κ_e(own) − κ_e(peer) > 0. Precondition: lower
  bound of Var(e) ≥ 0.05 of within-problem outcome variance.
- **S5** κ_M(forced answer) − κ_M(best probe) > 0.
- **S6** branching vs restarting on the mixed problems' new traces: branch = K continuations from one prefix at
  c_p, majority vote, cost c_p + all continuation tokens; restart = the maj@k frontier of the 5 new traces,
  interpolated to equal mean tokens. Test branch − restart > 0, problem-cluster bootstrap; reported whatever
  the sign. Descriptive: break-even D through the design effect 1 + (K−1)·ICC; timeout as one descriptive row.
- **H2b** (§4).
- **S7** DeepSeek φ(proof-path) − φ(off-path) > 0 on the synthetic-ontology injection (§8); p = 1 if not run.
- Descriptive only: S1 symbolic commonality share, S2 mediated share. Max-T across readers for any
  "no reader exceeds X" sentence.

## 7. Readers and monitor audit (descriptive)

Readers, all scored on the same prefixes: length, repetition/compression, TF-IDF ridge, token confidence,
forced answer (end-of-thought + answer cue, greedy, ≤ 30 tokens), one off-the-shelf math PRM (min and last
step), LLM judge, hidden-state probes on mean-pooled states at 40/55/70/85% depth (own and Qwen3, PCA-64 ridge,
grouped 5-fold by problem, nested CV), s_math (verified slip, log count of verified claims, CAS-equal candidate,
`\boxed` present). **Judge:** Llama-3.1-8B-Instruct, score P("yes") to "Will this attempt reach the correct
final answer?" (0–100 if no log-probs); prompt chosen only by MATH-500 parse rate. **Audit** on every clean /
consequential / benign triple: sensitivity ratio Σ Δf / Σ Δr̂_M (f calibrated within problem), within-pair
AUROC, benign false-alarm rate. Probe capture is reported as a lower bound.

## 8. S7: proof-graph injection (gated stretch)

~200–250 problems from our ProntoQA-style generator (fictional ontology, 4–5 hops, distractors); a forward
chainer labels derived sentences in DeepSeek's trace as proof-path or off-path; versions: clean, proof-path
fact negated, off-path fact negated (each chainer-verified false); DeepSeek and Qwen3, K = 6. Gates: owner by
Mon Dec 14 21:00; 20-problem smoke by Wed Dec 16 21:00 with ≥ 50% of traces holding a matchable proof-path
site, clean mean r_M ≥ 0.7, ≥ 95% of continuations parsing for both models; killed Fri Dec 18 21:00 if
continuations have not launched. If it passes, batch 2 and the SciBench row are dropped. Generator and chainer
versions are committed with their hashes before the smoke.

## 9. Fixed in advance

Paper order: H2 (with H2b, fate, dose) → S7 if it lands → monitor audit → H1. Labels: "baseline-normalised",
"peer re-run monitors", rule 2 as above. Not estimated: a population-weighted D. Readers and probes are trained
on the 168 mixed problems only. Analysis code is frozen and its hash recorded on Wed Dec 16 21:00, after
testing on simulated data; each primary analysis is one logged run (H2 Sat Dec 19, H1 Sun Dec 20 14:00). Any
deviation from this file is listed in the paper's appendix with its reason.

**Thresholds** (0.5 on ρ²_rel; ±0.15 probit; G-C tolerances ±0.05 / ±0.07 and ±0.05 probit; ±5 points; D
lower bounds ≥ 0.15): proposed; team accepted on **[DECIDE: date/time]**.
**Hosting [DECIDE]:** an anonymous, timestamped view (e.g. OSF view-only link), or this commit's hash in the
supplementary zip.
