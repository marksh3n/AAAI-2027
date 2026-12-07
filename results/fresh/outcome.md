# X5 outcome: fresh problems

Run once, as fixed in checks.md (commit 9cdbd51, pushed before any fresh trace existed). DeepSeek-R1-Distill-Qwen-1.5B,
600 MATH test problems at levels 3-5 outside MATH-500, 6 sources each (3,600 traces, all finished or at the limit),
1,322 traces still running at 4,096 tokens (373 problems, 138 with both outcomes, 698 pairs). Sources cost $3.54 on one H100.

| # | Check | Result | Reference (MATH-500 holdout) | Passed |
|---|---|---|---|---|
| 1 | restart(T8192,R5) vs envelope, lower bound > 0 | +0.49 [-0.37, 1.57] | +2.3 [0.5, 4.6] | no |
| 2 | probe(q0.25) - random(q0.25) within ±1 pp, CI covers 0 | +0.26 [-0.12, 0.63] | +0.24 [-0.43, 0.95] | yes |
| 3 | restart(T8192,R1) vs envelope, lower bound > 0 | +0.85 [0.44, 1.27] | +1.2 [0.5, 1.9] | yes |
| 4 | restart(T4096,R1) vs envelope below +1 pp | -0.54 [-0.94, -0.16] | -0.6 | yes |
| 5 | probe(q0.5) - random(q0.5) within ±1 pp | +0.32 [-0.08, 0.72] | +0.39 | yes |
| 6 | oracle - random(q_oracle), lower bound > 0 | +4.78 [4.09, 5.52] | +5.0 [3.8, 6.3] | yes |
| 7 | probe pooled - within AUROC at 4,096, lower bound > 0 | 0.601 - 0.560 = +0.041 [-0.003, 0.086] | 0.64 vs 0.52 | no |
| 8 | probe within-problem AUROC below 0.60 | 0.560 [0.507, 0.614] | 0.52 | yes |

6 of 8 passed; primary 1 of 2. Also: restart(T8192,R2) +0.99 [0.40, 1.56].

Descriptive: accuracy 0.864 [0.841, 0.884]; correct of 6 per problem {0: 20, 1: 22, 2: 12, 3: 25, 4: 27, 5: 82, 6: 412};
mixed 0.28 [0.24, 0.32]; ICC 0.50 [0.44, 0.56]; two attempts disagree 0.117 [0.102, 0.134]; 75.5% of wrong attempts
in mixed problems; 9.0% of wrong attempts hit the limit; paragraph-count readout within 0.515, pooled 0.478.
