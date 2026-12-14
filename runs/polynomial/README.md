# Polynomial: run results and metadata

The per-run results behind the Polynomial rows of [docs/RESULTS.md](../../docs/RESULTS.md) and [docs/POLYNOMIAL_RESULTS.md](../../docs/POLYNOMIAL_RESULTS.md). Small JSON only.

```
runs/polynomial/
  tiny/    5 tasks x 6 items per task (data_subsets/*_T5_n6_s0): polynomial r = 8 and its own additive r = 8 control
  parity/  additive r = 8, vanilla, 5e-4, seed 41, Symbol-QA: checked against runs/sparse/tiny (failed, see below)
    <dataset>/<method>/<operator>/<run>/seed_<s>/
```

| Folder | Runs | What they are |
|---|---|---|
| tiny | 12 + 12 (planned) | report runs (tasks 0 to 4), 3 datasets x 2 seeds, `vanilla` and `si_sd_replay`, all at 5e-4: polynomial r = 8 (lambda = 0.25, fixed) and additive r = 8 on the same hardware. **Done so far: Symbol-QA vanilla seed 41, both arms (Dec 10). The other 22 were queued on Dec 14 and had not run at submission.** |
| parity | 1 | additive r = 8 Symbol-QA vanilla seed 41 against the team's cell: same summary metrics (final 20.0, immediate 80.0, forgetting 75.0) but a different accuracy matrix (largest cell difference 0.17) and 91 of 150 generated answers different. Parity **failed**, so these runs do not share the team's tables; polynomial is compared only with its own Hoffman2 control. |

## Hardware

UCLA Hoffman2 (Slurm cluster), one NVIDIA A100 per run, PyTorch 2.11.0 with CUDA 12.6 in the stock PyTorch container (`docker://pytorch/pytorch:2.11.0-cuda12.6-cudnn9-runtime`) through Apptainer, the rest of `requirements.lock.txt` on top. Setup: `scripts/hoffman2_setup.sh`; job script: `slurm/run_hoffman2.sbatch`.

## Learning rate

5e-4 for every arm and method, fixed by design. Polynomial starts on exactly the additive path (B = 0 at initialization), so it is run at the additive base's rate and not tuned: the question is what the update rule does under the same optimization.

## Files in each run folder

As in [runs/sparse/README.md](../sparse/README.md): `manifest.json` (now also `poly_lambda` and `poly_mode`), `stages.jsonl`, `results/seed_<s>/results.json` (with the per-question `detail_log`), `hyperparameters.json`, `mem_log.jsonl`, and the training config and timing. Polynomial runs with a square-term measurement also hold `poly_report.json` (`scripts/poly_report.py`: the size of the lambda M*M term against M, and the realized rank of the update).

Not here: adapters, tokenizers, replay data. A rerun brings them back.

## Rebuild

```bash
python scripts/results_table.py runs/polynomial/tiny --scale tiny --out results/poly_table
python scripts/poly_report.py <a polynomial run dir> --json <run dir>/poly_report.json
```
