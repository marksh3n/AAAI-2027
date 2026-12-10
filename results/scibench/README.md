# SciBench transfer run (paper Section 5.8, Appendix Table "tab:scibench")

Model: DeepSeek-R1-Distill-Qwen-1.5B throughout. Some result files say "qwen3" only because the analysis reuses
the loader for non-DeepSeek models in src/analysis/inputs.py (layer 20, folder name `qwen3/`); no Qwen3 model
is involved.

- `checks.md`: the eight checks, written to this file 2026-12-10T03:52:29Z (UTC), before any trace was generated;
  not publicly registered at the time.
- `problems.jsonl`: 580 SciBench problems in a fixed-seed order (src/scibench/build_problems.py), sha256 2c2f496c...
- src/scibench/grade.py: 5% relative-error grader after the audit fixes; grade_v0.py: the grader before the audit.
- src/scibench/analyze.py: discrimination, restarts and consistency (wraps src/analysis/fresh.py functions);
  D and capture use src/analysis/replicate.py unchanged.
- src/scibench/running_at_T.py: post hoc "still running at T tokens" monitor.
- Results: fresh_summary.json (post-fix grader) and fresh_summary_grader_v0.json, equal_compute.csv,
  D_capture_summary.csv (+ _grader_v0), D_capture_readouts.csv, rerun_monitors.csv, running_at_T.json.

Sources were generated with `E0_TAG=-scibench modal run scripts/replication_modal.py --step sources --samples 6`
in the problem order; generation stopped after the first 269 of the 580 problems, before any analysis.
Of the 300 cohort cuts selected under the cap in checks.md (whole problems, seed 0), 275 (52 problems) were re-run.
