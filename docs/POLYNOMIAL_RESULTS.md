# Polynomial update: results

Status Dec 14: 2 of 24 report runs done (Symbol-QA, vanilla, seed 41, both arms); the other 22 were queued on Hoffman2 and had not started at submission. Tables below hold only the finished runs.

Operator: `W + M + lambda (M ⊙ M)`, `M = rho B A`, `rho = alpha / r = 2`, lambda = 0.25 fixed, r = 8 (8.72M trainable parameters, the same as additive r = 8). Shared LoRA. Qwen3-1.7B-Base, tiny scale (5 tasks x 6 items), 5e-4 for both arms and both methods.

## Rows for docs/RESULTS.md

These use the team's column layout and hold **only the runs that finished** (Symbol-QA, vanilla, seed 41, both arms). "not run" means the cell was queued on Hoffman2 and did not run before submission. Polynomial is compared with **its own additive r = 8 control on Hoffman2**, not with the team's base, because the parity check failed (see runs/polynomial/README.md). With one seed and one dataset there is no 95% CI, W/T/L or seed gap.

### Section 3.1, shared allocation (tiny, Symbol-QA, seed 41 only)

| Arm | Active rank | Vanilla % | Difference, pp | Anchored % | Difference, pp |
|---|---|---|---|---|---|
| Additive r = 8, Hoffman2 control (5e-4) | 8 | 20.0 | reference | not run | reference |
| Polynomial r = 8, lambda = 0.25 (5e-4) | up to 44 (not measured) | 10.0 | -10.0 | not run | not run |

### Table 1 row (tiny), Polynomial

| Arm | Stored / active rank | Trainable params | Vanilla: final retention (%) | Delta vs base, pp [95% CI] | W/T/L pairs | Anchored: final retention (%) | Delta vs base, pp [95% CI] | W/T/L pairs |
|---|---|---|---|---|---|---|---|---|
| Polynomial (vs its Hoffman2 control; Symbol-QA s41 only) | 8 / up to 44 | 8.72M | 10.0 | -10.0 [n/a, 1 cell] | 0/0/1 | not run | not run | not run |

### Table 2 row (tiny), secondary metrics

| Arm | Vanilla: forgetting (%) | immediate acquisition (%) | peak train GPU (GiB) | LR | seed gap (pp) | Anchored: forgetting (%) | immediate acquisition (%) | peak train GPU (GiB) | LR | seed gap (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| Additive r = 8, Hoffman2 control | 75.0 | 80.0 | - | 5e-4 | n/a (1 seed) | not run | not run | not run | 5e-4 | not run |
| Polynomial | 83.3 | 76.7 | 4.5 | 5e-4 | n/a (1 seed) | not run | not run | not run | 5e-4 | not run |

### Table 3 row (tiny), final retention per dataset (seed 41 only)

| Arm | Vanilla: Symbol-QA | LLM-QA | Real-QA | Anchored: Symbol-QA | LLM-QA | Real-QA |
|---|---|---|---|---|---|---|
| Additive r = 8, Hoffman2 control | 20.0 | not run | not run | not run | not run | not run |
| Polynomial | 10.0 | not run | not run | not run | not run | not run |

### Summary point (for section 1)

**Polynomial (`W + M + 0.25 (M ⊙ M)`, shared LoRA, 5e-4, compared with its own additive r = 8 control on Hoffman2).** One cell finished (Symbol-QA, vanilla, seed 41): 10.0 against 20.0 final retention, with acquisition 76.7 against 80.0 and forgetting 83.3 against 75.0. Both arms forget tasks 0 to 3 completely; the whole gap is the last task, 3 of 6 questions against 6 of 6. Symbol-QA under vanilla training cannot separate operators (every arm that keeps only the last task reads 20.0, section 3.1), and the parity rerun of an identical additive configuration changed 91 of 150 answers, so a 3-question gap is within run-to-run noise. Read as a tie or a slight deficit, not a benefit. This is the expected behaviour: B starts at zero and the square term's gradient is 2 lambda M times the additive one, so with about 10 steps per task M stays small and the lambda M*M term (which could lift the update to rank 44 from the same 8.72M parameters) is effectively inactive. The rate was held at the base's 5e-4 on purpose; an underperforming polynomial there is the result. The other 22 report runs (LLM-QA, Real-QA, seed 42, and every anchored run, both arms) were queued and had not run at submission.

### Not run

The 22 queued report runs above; the square-term measurement and realized rank (`scripts/poly_report.py`); polynomial merged (`merge`, `si_sd_replay_merge`); mid scale; the relative-lambda arm (`--poly-mode relative`); a lambda sweep.

## Local RTX 4060 runs (second machine, own additive control)

Run on Dec 14 on an RTX 4060 (8 GB) under Windows, with the same code, settings and 5e-4 rate. These are compared only with the additive control from the same machine. Each run, training plus evaluation of every task, takes a few minutes.

| Dataset | Method | Seed | Additive final / immediate / forgetting % | Polynomial final / immediate / forgetting % | Final difference, pp |
|---|---|---|---|---|---|
| Symbol-QA | vanilla | 41 | 20.0 / 60.0 / 50.0 | 20.0 / 66.7 / 58.3 | 0.0 |
| LLM-QA | vanilla | 41 | 26.7 / 93.3 / 83.3 | 20.0 / 90.0 / 87.5 | -6.7 |
| Real-QA | vanilla | 41 | 56.7 / 100.0 / 54.2 | 53.3 / 100.0 / 58.3 | -3.3 |
| mean | vanilla | 41 | 34.4 | 31.1 | -3.3 |

Seed 42 and anchored (`si_sd_replay`) runs were in progress at the time of writing.

### Informal check: 4060 additive vs Sathvik's A100 additive (r = 8, 5e-4, final retention %)

A100 numbers are from `runs/sparse/tiny/*/*/additive/r8_all_qwen3-1.7b-base_T5_n6` on team main. The polynomial comparison above does not depend on this table; it only shows how far the second machine drifts from the team's.

| Dataset | Method | Seed | A100 (Sathvik) | RTX 4060 | Hoffman2 A100 |
|---|---|---|---|---|---|
| Symbol-QA | vanilla | 41 | 20.0 | - | 20.0 |
| Symbol-QA | vanilla | 42 | 20.0 | - | - |
| LLM-QA | vanilla | 41 | 20.0 | 26.67 | - |
| LLM-QA | vanilla | 42 | 20.0 | - | - |
| Real-QA | vanilla | 41 | 66.67 | - | - |
| Real-QA | vanilla | 42 | 60.0 | - | - |
| Symbol-QA | anchored | 41 / 42 | 23.3 / 20.0 | - | - |
| LLM-QA | anchored | 41 / 42 | 33.3 / 26.7 | - | - |
| Real-QA | anchored | 41 / 42 | 40.0 / 50.0 | - | - |

## Per-run results so far (Hoffman2)

| Dataset | Method | Operator | Seed | Final % | Immediate % | Forgetting % | Peak train GPU (MB) |
|---|---|---|---|---|---|---|---|
| Symbol-QA | vanilla | polynomial | 41 | 10.0 | 76.7 | 83.3 | 4567 |
| Symbol-QA | vanilla | additive (Hoffman2) | 41 | 20.0 | 80.0 | 75.0 | - |
