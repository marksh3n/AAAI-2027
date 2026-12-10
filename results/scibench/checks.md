# SciBench transfer run: checks written before any trace was generated

Written 2026-12-10T03:52:29Z (UTC), before the Modal sources run started. Not publicly registered.
problems.jsonl sha256 2c2f496c77c2dba3d6e64bdbd069bae6809d704bca0694b9413eeec3242b2bcd (580 SciBench problems, 10 textbooks).

Setup fixed in advance: DeepSeek-R1-Distill-Qwen-1.5B, the paper's sampling (T 0.7, top-p 0.95, 32,768 tokens),
6 sources per problem, layer-20 state at 4,096 tokens, cut at 4,096, 8 re-runs per cohort cut (cohort rule as in
the paper: finished sources past 4,096 in problems with both outcomes, >= 2 per problem). If the bank would cost
more than the credit allows, whole cohort problems are subsampled at random (seed 0) to at most 300 cuts.
Grading: the last \boxed{} answer is parsed to a number and counted correct if within 5% relative error of the gold
(SciBench's rule), also accepting the gold scaled by a power of ten written in the unit. Limit-hit = wrong.
Grader audit: agreement with a 1% tolerance and a reading of 50 random answers graded wrong.
Analysis code: the repo's analysis/fresh.py (discrimination, restarts, consistency) and analysis/replicate.py
(D, capture), unchanged.

## Primary checks (predictions from the MATH-500 results)
1. Outcome probe at 4,096 tokens: pooled minus within-problem AUROC, lower 95% bound > 0.
2. D at 4,096 on the cohort: lower 95% bound > 0.
3. Largest free-readout capture of D (point estimate) <= 0.10.
4. Probe restarts minus random restarts at 25%: point within +-1 accuracy point and 95% interval covers 0.

## Secondary checks
5. Outcome probe within-problem AUROC < 0.60.
6. ICC (one-way, 6 attempts) > 0.4.
7. Hindsight restarts minus random, lower bound > 0.
8. Timeout at 8,192 tokens with 1 restart vs the majority-vote / first-to-finish envelope, lower bound > 0.

If the cohort has fewer than 20 problems, checks 2-3 are reported as underpowered rather than passed or failed.
Every check is reported, pass or fail.
