# X5 confirmation checks: fresh problems

Fixed 2026-12-06, before any fresh source trace exists. Run once; every check is reported.

Population: `results/fresh/problems.jsonl` (sha256 7f60e8fc9893f25b), MATH test problems at levels 3-5 outside
MATH-500, in seeded order. DeepSeek-R1-Distill-Qwen-1.5B (`E0_MODEL` unset), the paper's settings: T 0.7, top-p 0.95,
32,768 tokens, 6 sources per problem. Sources run in file order under a budget; every problem whose six sources
finish is analyzed. A source at the token limit counts as wrong.

Analysis: `src/analysis/fresh.py` as committed with this file, unchanged. Policies, orders, baseline (upper envelope of
maj@k and short-1@k at equal tokens) and probe (layer-20 logistic regression at 4,096, grouped out-of-fold) as in
the equal-compute table. One difference: states come from the sampled token ids, not re-tokenized text.

Primary
1. Timeout pays: restart(T8192, R5) vs envelope, lower 95% bound > 0.
2. The probe adds nothing over random at the same rate: probe(q0.25) minus random(q0.25) within ±1 pp (point) and
   its 95% interval covers 0.

Secondary
3. restart(T8192, R1) vs envelope, lower 95% bound > 0.
4. restart(T4096, R1) vs envelope below +1 pp, point.
5. probe(q0.5) minus random(q0.5) within ±1 pp, point.
6. Room exists: oracle minus random(q_oracle), lower 95% bound > 0.
7. The probe reads difficulty: pooled minus within-problem AUROC at 4,096, lower 95% bound > 0.
8. Within problems the probe is weak: within-problem AUROC at 4,096 below 0.60, point.

Descriptive, no check: accuracy, correct attempts per problem, ICC, share of mixed problems, what each timeout flags,
the paragraph-count readout.

Reference values (MATH-500 holdout, 183 problems): 1. +2.3 [0.5, 4.6]; 2. +0.24 [−0.43, 0.95]; 3. +1.2 [0.5, 1.9];
4. −0.6; 5. +0.39; 6. +5.0 [3.8, 6.3]; 7. 0.64 vs 0.52 (970 traces); 8. 0.52.
