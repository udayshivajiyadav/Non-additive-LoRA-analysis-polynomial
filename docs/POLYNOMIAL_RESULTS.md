# Polynomial update: results

Status Dec 14: 2 of 24 report runs done (Symbol-QA, vanilla, seed 41, both arms); 22 queued on Hoffman2. Rows marked *pending* fill in from `scripts/results_table.py runs/polynomial/tiny`.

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

### Summary point (draft, for section 1)

**Polynomial (`W + M + 0.25 (M ⊙ M)`, shared LoRA, 5e-4, compared with its own additive r = 8 control on Hoffman2).** *Pending the full grid.* First cell (Symbol-QA, vanilla, seed 41): 10.0 against 20.0 final retention, with lower acquisition (76.7 against 80.0) and higher forgetting (83.3 against 75.0); one cell of 6 questions per task cannot separate the arms. Its update can reach rank r(r+3)/2 = 44 from the same 8.72M parameters, but the square term's gradient is 2 lambda M times the additive one and M starts at zero, so whether the nonlinearity is active at all is measured directly (`poly_report.py`: the norm of lambda M*M against M, and the realized rank). Run at the base's rate on purpose: an underperforming polynomial at 5e-4 is the result, not a tuning problem.

### Not run

Polynomial merged (`merge`, `si_sd_replay_merge`), mid scale, the relative-lambda arm (`--poly-mode relative`), and a lambda sweep.

## Per-run results so far

| Dataset | Method | Operator | Seed | Final % | Immediate % | Forgetting % | Peak train GPU (MB) |
|---|---|---|---|---|---|---|---|
| Symbol-QA | vanilla | polynomial | 41 | 10.0 | 76.7 | 83.3 | 4567 |
| Symbol-QA | vanilla | additive (Hoffman2) | 41 | 20.0 | 80.0 | 75.0 | - |
