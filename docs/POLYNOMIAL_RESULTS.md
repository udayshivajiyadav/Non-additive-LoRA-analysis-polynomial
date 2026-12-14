# Polynomial update: results

Status Dec 14: 2 of 24 report runs done (Symbol-QA, vanilla, seed 41, both arms); the other 22 were queued on Hoffman2 and had not started at submission. Rows marked *pending* fill in from `scripts/results_table.py runs/polynomial/tiny` when they run.

Operator: `W + M + lambda (M ⊙ M)`, `M = rho B A`, `rho = alpha / r = 2`, lambda = 0.25 fixed, r = 8 (8.72M trainable parameters, the same as additive r = 8). Shared LoRA. Qwen3-1.7B-Base, tiny scale (5 tasks x 6 items), 5e-4 for both arms and both methods.

## Rows for docs/RESULTS.md

These use the team's column layout. Polynomial is compared with **its own additive r = 8 control on Hoffman2**, not with the team's base, because the parity check failed (see runs/polynomial/README.md). It sits in its own result set, like moment-gated's anchored runs.

### Section 3.1, shared allocation (tiny)

| Arm | Active rank | Vanilla % | Difference, pp | Anchored % | Difference, pp |
|---|---|---|---|---|---|
| Additive r = 8, Hoffman2 control (5e-4) | 8 | *pending* (Symbol-QA s41: 20.0) | reference | *pending* | reference |
| Polynomial r = 8, lambda = 0.25 (5e-4) | up to 44 | *pending* (Symbol-QA s41: 10.0) | *pending* (Symbol-QA s41: -10.0) | *pending* | *pending* |

### Table 1 row (tiny), Polynomial

| Arm | Stored / active rank | Trainable params | Vanilla: final retention (%) | Delta vs base, pp [95% CI] | W/T/L pairs | Anchored: final retention (%) | Delta vs base, pp [95% CI] | W/T/L pairs |
|---|---|---|---|---|---|---|---|---|
| Polynomial (vs its Hoffman2 control) | 8 / 8 | 8.72M | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |

### Table 2 row (tiny), secondary metrics

| Arm | Vanilla: forgetting (%) | immediate acquisition (%) | peak train GPU (GiB) | LR | seed gap (pp) | Anchored: forgetting (%) | immediate acquisition (%) | peak train GPU (GiB) | LR | seed gap (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| Additive r = 8, Hoffman2 control | *pending* (Sym s41: 75.0) | *pending* (Sym s41: 80.0) | *pending* | 5e-4 | *pending* | *pending* | *pending* | *pending* | 5e-4 | *pending* |
| Polynomial | *pending* (Sym s41: 83.3) | *pending* (Sym s41: 76.7) | 4.5 (Sym s41) | 5e-4 | *pending* | *pending* | *pending* | *pending* | 5e-4 | *pending* |

### Table 3 row (tiny), final retention per dataset (mean of 2 seeds)

| Arm | Vanilla: Symbol-QA | LLM-QA | Real-QA | Anchored: Symbol-QA | LLM-QA | Real-QA |
|---|---|---|---|---|---|---|
| Additive r = 8, Hoffman2 control | *pending* (s41: 20.0) | *pending* | *pending* | *pending* | *pending* | *pending* |
| Polynomial | *pending* (s41: 10.0) | *pending* | *pending* | *pending* | *pending* | *pending* |

### Summary point (for section 1)

**Polynomial (`W + M + 0.25 (M ⊙ M)`, shared LoRA, 5e-4, compared with its own additive r = 8 control on Hoffman2).** One cell finished (Symbol-QA, vanilla, seed 41): 10.0 against 20.0 final retention, with acquisition 76.7 against 80.0 and forgetting 83.3 against 75.0. Both arms forget tasks 0 to 3 completely; the whole gap is the last task, 3 of 6 questions against 6 of 6. Symbol-QA under vanilla training cannot separate operators (every arm that keeps only the last task reads 20.0, section 3.1), and the parity rerun of an identical additive configuration changed 91 of 150 answers, so a 3-question gap is within run-to-run noise. Read as a tie or a slight deficit, not a benefit. This is the expected behaviour: B starts at zero and the square term's gradient is 2 lambda M times the additive one, so with about 10 steps per task M stays small and the lambda M*M term (which could lift the update to rank 44 from the same 8.72M parameters) is effectively inactive. The rate was held at the base's 5e-4 on purpose; an underperforming polynomial there is the result. The other 22 report runs (LLM-QA, Real-QA, seed 42, and every anchored run, both arms) were queued and had not run at submission.

### Not run

The 22 queued report runs above; the square-term measurement and realized rank (`scripts/poly_report.py`); polynomial merged (`merge`, `si_sd_replay_merge`); mid scale; the relative-lambda arm (`--poly-mode relative`); a lambda sweep.

## Per-run results so far

| Dataset | Method | Operator | Seed | Final % | Immediate % | Forgetting % | Peak train GPU (MB) |
|---|---|---|---|---|---|---|---|
| Symbol-QA | vanilla | polynomial | 41 | 10.0 | 76.7 | 83.3 | 4567 |
| Symbol-QA | vanilla | additive (Hoffman2) | 41 | 20.0 | 80.0 | 75.0 | - |
