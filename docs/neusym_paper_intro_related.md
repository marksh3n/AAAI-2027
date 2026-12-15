# NeusymBridge paper: §1 Introduction and §7 Related work (draft)

Companion to `NeusymBridge/paper_skeleton.md` (claim, abstract, Figure 1, threats box) and
`NeusymBridge/method_draft.md` (§2–§5). Results fill [brackets]; each bracket names the test that
fills it. Budget: §1 ≤ 1.0 page, related work ≤ 0.6 page (skeleton §5). Density rule: ≤ 3 numbers per paragraph.
Every number written out here is from a committed file, listed at the end.

---

## 1 Introduction

Midway through a number-theory problem, DeepSeek-R1-Distill-Qwen-1.5B writes "17 + 7 = 27". The sum is 24;
the model does not notice, and the trace still ends with the right answer. A system holding a half-finished
trace like this one has three moves: let the model continue, hand the text to another model, or throw it away
and start over. Monitors that read the trace are meant to say which. Each move bets on what the first half of a
trace is worth. Continuing bets that the prefix is an asset; handing off bets that its value survives a reader
that did not write it; monitoring bets that the prefix tells you which way to go. We test all three bets on
traces whose futures we can resample, and with errors an exact checker can certify.

Handing a trace off raises the sharpest version of the question: what does an error in it cost the next reader,
compared with the model that wrote it? Answering needs two things that natural traces do not give. The first is knowing that the edit *is* an error.
We use an exact arithmetic checker: it finds a claim "a op b = d" that the author, DeepSeek-R1-Distill-Qwen-1.5B,
computed correctly and wrote again later, and we change one digit of d, which the checker certifies as false. Such
slips do happen unprompted, but rarely (8 single-digit slips of a reused value in 5,361 finished traces), so only
injection can study them at scale. The second is separating the harm of *depending* on a false value from the
harm of reading text the model would not have written, since hand-made edits are off-policy (Macar et al. 2025).
For this we change one digit of the claim's operand instead: the claim is now false too, in the same line, but
the value the trace goes on to use is still right. Both are one-digit hand edits of the same claim, and the
checker certifies both as false; whether the operand edit costs anything is itself measured (H2b), not assumed.

The author and a peer, Qwen3-1.7B, each continue the clean and both edited prefixes several times, and we
measure each edit's cost in probit units beyond each continuer's own baseline. Because a latent-scale gap alone
can come from a baseline difference when the model is misspecified (supplement), we read a gap only when the
plain share of successes lost agrees with it. Crossing authorship, with Qwen3 also writing
prefixes that both models continue, separates "the model reading its own text" from "the weaker or more fragile
model". A panel repeats the contrast across [n] continuers from four model families (Qwen,
Llama, Phi, SmolLM; 1.7–8B) and [m] datasets, with Llama-8B also writing prefixes. In every continuation the
checker tracks the false value: repaired, carried forward or routed around. [H2 sentence: who pays more, latent
gap with CI.] [H2b sentence: share of the harm that needs the reuse.] [H2x sentence: whether the gap follows
authorship or the model.] [Fate sentence.]

The commitment shows even without an error, and it explains a disagreement in the literature. Under a tight
shared token cap, continuing a running trace beats stopping it and starting again, as recent work finds for math
and for coding agents (Bulut 2026; Srinivasan et al. 2026), and as we find on every model and benchmark we test.
With room to finish, that advantage disappears, much as parallel sampling overtakes longer thinking at large
budgets (Ghosal et al. 2025); once the budget buys several attempts that are voted, branching from the prefix loses to fresh traces at equal tokens, and each doubling of the cut costs it another 2.4
points (from 4 at 512 tokens to 12 at 4,096). A trace still running at the cut is already a worse bet, and its prefix ties its continuations
together, so voting over them gains little. Knowing which prefixes to abandon is therefore worth something, and
we price it: a few points over fresh voting for a free reader as informative as three re-runs.

Certifying an error is not knowing what it costs. We therefore audit the readers a deployment could actually
use (length, the model's confidence, a forced early answer, a process reward model, LLM judges at 8B and 24B,
and probes on hidden states) on the same prefix triples: does a reader's score fall as far as the model's
success does on the consequential edit, and does it move only as far as success does on the operand edit? Used as a restart rule with every token charged,
how much of the start-over prize does each recover? [Monitor sentence: sensitivity, operand false alarms, share of
the prize.]

Our contributions are:
- **A new contrast and measurement.** A checker-certified error transplanted from its author to other
  continuers, read as harm beyond baseline against a control edit on the same claim, with crossed authorship
  and the error's checked fate (§3).
- **The start-over decision, priced.** Branching and restarting compared at equal tokens with every token charged,
  across two model families, two benchmarks and three cuts: continuing wins only under tight token caps, and
  branching loses more the later the cut (§4).
- **A new measurement.** A monitor audit on certified errors that separates noticing an error from knowing its
  cost, and each reader priced as a restart rule (§5).
- **Checks built into the design.** Problems and cut points come from traces independent of the measured ones;
  the panel reports every cell where the continuer can solve the problems (§2, §3).

Scope: models of 1.5–8B and arithmetic claims the checker can verify, which occur in [s]% of MATH problems
([x]% GSM8K; SciBench and OlympiadBench only if their panel cells are admitted). [s] comes from
`results/neusym/runs/gate_GI.json`; it is not yet computed.

*(≈ 720 words; one AAAI page holds ≈ 850 with the contribution list. Numbers per paragraph: ¶1 0, ¶2 2, ¶3 0
outside brackets, ¶4 0, list 0, scope 1.)*

---

## 7 Related work

**Injected errors in a model's own reasoning.** Corrupting one step and letting the model continue is an
established probe. Jia and Mu (2026) corrupt one step for three models, each continuing its own prefix, and
find task difficulty explains most of the outcome: easy tasks bypass the error, hard ones propagate it. Phan et
al. (2026) inject arithmetic errors and find models often still answer correctly; Firke and Walte (2026) find
one corrupted step raises later errors but most traces still end correct; von Recum et al. (2026) find
robustness to interventions in a model's own chain of thought grows with scale. Each has the model continue
its own corrupted text. We move the same certified error to other continuers, set it against a control edit on
the same claim, and read harm beyond each continuer's baseline.

**Resampling and off-policy edits.** Thought Anchors (Bogdan et al. 2025) measures a sentence's importance
by resampling continuations, and Thought Branches (Macar et al. 2025) shows that hand-written edits are
off-policy and can have small, unstable effects compared with resampled ones. The second result is why our
control edits the same claim: both prefixes are one-digit hand edits, and only one puts a false value on the
path the trace was about to take. Being edits of the same kind need not make them equally surprising to the
model, so we measured it: the author's log-probability of the edited digit does not differ between the two
edits (paired difference −0.15 nats, 95% CI [−0.58, 0.28]). Injected errors are still not the errors a model
makes: fine-tuning on them transfers poorly to a model's own errors (Wu et al. 2025). We therefore claim
what a certified error costs, not how often models make one.

**Continuation by another model.** Cheng et al. (2026) transfer chain-of-thought prefixes between models and
use the receiver's agreement as a stopping signal; this is a peer re-run monitor, and we credit it as one. Lu
et al. (2025) find that reasoning chains finished by another model often keep their accuracy. A non-archival
study (therootof3 2026) finds that resampling-based sentence importance measured on one model does not transfer
to Qwen3-1.7B as the reader. Ballon et al. (2026) truncate traces and re-inject them into other models: stronger
targets often repeat a weaker source's wrong answer, less so when they may keep reasoning. Their errors are
natural and scored on the final answer; ours is one certified edit with a control edit on the same claim.

**Own versus external errors.** Tsui (2025) places the same wrong answer in the assistant or the user turn and
finds models fix it far less often in their own turn; Chen et al. (2026) hold a wrong claim byte-identical and
vary only its role tag, and find much of that gap follows the label. Both vary who the text is *said* to be
from, inside one model. We vary which model actually wrote it: the same tokens, continued by their author and
by a peer, with no role label in either case.

**Monitors and within-problem evaluation.** Pooled AUROC of prefix monitors largely measures problem difficulty
(Bulut 2026; EsfandyariDoulabi et al. 2026, for agents); within a problem, early prefixes rank attempts poorly
(Srinivasan et al. 2026, for coding agents) and phase-aligned within-question probes help (He et al. 2026).
Probes can read an imminent mention rather than the final answer, so their capture is a lower bound (Han et
al. 2026). Asked directly, models find reasoning mistakes poorly but fix them once told where they are (Tyen et al.
2024), and their stated step confidence barely drops at their own math errors (Theron 2026). Process reward
models (Lightman et al. 2023; EST-PRM 2026, validated with injected calculation errors) score steps; our audit asks a different question: whether a reader's score moves in proportion to what
a certified error actually costs, and stays put when it costs nothing.

**Symbolic verification of reasoning.** VeriCoT (2025) checks chain-of-thought steps logically, and
neuro-symbolic PRMs (Zi et al. 2026) use a deterministic verifier as a hard filter on step validity and build
negatives by symbolic perturbation. Here the checker has a different role: it certifies the intervention,
fixing exactly what is wrong in the prefix and where, while the neural models' continuations measure what that
error does.

**Measurement.** D is an intraclass correlation (Shrout and Fleiss 1979), its re-run estimate is limited by a
noise ceiling, and re-run capture follows Spearman–Brown (Spearman 1910; Brown 1910); generalizability theory
(Brennan 2001) frames D and the peer-reachable share as variance components, as Hardy et al. (2026) do for
benchmark scores. Duan (2026) applies a noise ceiling to per-problem RL gains; we apply it to prefixes within a
problem.

*(≈ 680 words, over the 0.6 page: first cuts, in order: the last two sentences of "Monitors", Duan, the therootof3 sentence.)*

---

## Checks for whoever edits this

- **Numbers in the text and their sources.** 8 slips in 5,361 traces: `results/neusym/natural_slips_strict.json`.
  56% of MATH problems: skeleton bracket, to be recomputed on E1 (`results/neusym/runs/gate_GI.json`). Four
  families and 1.7–8B: `src/replication/spec.py`. Start-over numbers: `results/neusym/start_over/summary.json`
  (every set: S6, prize, pool check), `results/neusym/b4/d_m.json` (0.391 [0.325, 0.454]). The slip:
  `natural_slips_strict.json`, problem 12262, sample 0 (trace correct).
- **Citations.** All from the opened-page tables in `NeusymBridge/revision_plan_v6.md` §2a and §4. Left out on
  purpose because they are marked "(verify)" there: DeltaBench, Kirin, Cheng et al.'s model
  list. arXiv ids: Jia & Mu 2609.25366, Phan 2603.16331, Firke & Walte 2612.11852, von Recum 2602.07470,
  Thought Anchors 2506.19143, Thought Branches 2510.27484, Cheng 2605.28913, Lu 2512.20647, Bulut 2609.03436,
  EsfandyariDoulabi 2610.05572, Srinivasan 2610.35971, PAIR (He et al.) 2609.36461, Han 2611.11892, EST-PRM
  2606.00437, VeriCoT 2511.04662, Zi 2608.26329, Hardy 2612.12308, Duan 2610.04978. Already in the shared
  `refs.bib`: bulut2026problem, bogdan2025anchors, macar2025branches, lightman2023lets, mustahsan2025icc (ICC,
  optional). The rest need entries.
- **Lu et al.** lists an author who may conflict (plan §13.4): cite in the third person only, as written.
- **Bulut; Srinivasan et al.** (checked Dec 15 on arXiv): Bulut continues the model's own prefix for 1,024 more
  tokens and compares single attempts at matched total tokens (Gemma-4 E4B, Ministral-3 3B, 89 MATH problems);
  Srinivasan et al. replay recorded coding-agent runs under a shared cap, sunk tokens charged. Neither votes. Our
  cap analysis (`results/neusym/start_over/capped_*.json`) reproduces "continue wins" at tight caps. Quote only
  their abstracts until the PDFs are checked.
- **Budget crossover is not ours to claim:** parallel sampling overtaking longer sequential thinking at large
  budgets is known (2604.05868, citing Ghosal et al. 2025 — verify both); Re-FORC (2511.02130) learns
  extend-or-restart decisions for partial traces (cite in "Monitors"). We claim the mid-trace decision measured on
  the same traces under both regimes, the depth effect, its cause, and the monitor's price.
- **The LessWrong post** is non-archival; keep the "non-archival" label, or drop the sentence if a reviewer
  objects.
- **Not claimed as new** (plan §4 "never claim" list): noise ceilings, ICC, Spearman–Brown, G-theory,
  within-problem scoring, prefix transplants, peer-agreement monitors, resampling importance, error injection,
  symbolic perturbation. The contribution bullets claim only the contrast, the audit and the checks.
- **Own prior work** (the D paper, accepted at the AAAI-27 Bench2Evidence Bridge, non-archival): cite it in the
  third person for double-blind review, and say what this paper adds beyond D (the certified error, the control
  edit, crossed authorship, the audit).
- **H1**: slope-ratio bivariate probit, K = 12; report λ² with its interval beside the D lower bounds, the
  bootstrap's completion and the both-mixed stratum. Keep it out of the contribution list unless its interval is
  informative.
- **Read Dec 14 evening (abstracts only):** Wu, Kapur, Sahai, Russell 2025, arXiv 2512.02389 (training on injected
  errors does not transfer to on-policy errors; about training, not measurement); Theron 2026, arXiv 2611.31228
  (verbalized confidence near chance, AUROC 0.50–0.56, at natural math errors); Tyen et al. 2024, arXiv 2311.08516,
  Findings of ACL 2024 (now verified; was "(verify)"). TRACE 2609.35387 (surprisal spikes for answer-level
  calibration) is not cited: it does not localize errors. The −0.15 [−0.58, 0.28] in "Resampling" is from
  `results/neusym/local/editlp_summary.json`.
- **New citations (read Dec 14):** Tsui 2025, arXiv 2507.02778 (Self-Correction Bench, COLM 2026); Chen, Su, Lin,
  Li, Chiang 2026, arXiv 2606.05976; Ballon, Verbeken, Ginis, Algaba 2026, arXiv 2601.23163 (NeurIPS 2026 E&D).
  None plants a checker-certified error with a control edit; none varies the actual author with the text fixed.
  Do not claim "first": say what differs.
