#!/usr/bin/env python3
"""Plan, print, and optionally submit the sbatch jobs for an experiment grid.

Run from the repo root (on the grid when submitting):
    python scripts/make_grid.py --tier smoke                      # print only (default)
    python scripts/make_grid.py --tier lean --scale tiny --datasets all --budget 24
    python scripts/make_grid.py --tier minimum --skip-done --submit

Scales. 'mid': 5 tasks, every item. 'tiny': 5 tasks x 6 items = 30 items per
dataset (a stratified subset built once into data_subsets/, identical for every
method and seed), 2 seeds. Tiny evaluations rest on 30 items per dataset, so
only large differences between methods are detectable.

Arms. Sparse stores rank 8 split into groups of g = 1, 2, 4 (8, 4, 2 groups); with
top-1 the active rank per token is g, so dense add_r1 / add_r2 / add_r4 are the
*active-rank* controls and add_r8 the *stored-parameter* control. sparse_g8 (one
group) and sparse_all (every group active) must reproduce add_r8: correctness
checks, not experimental arms. `--tier ranks` runs the whole sweep.
moment_r8 (moment-gated, merged only) is tuned by `--tier lr_merged` together with
the merged base and run by `--tier moment`; its comparison is add_r8 merged.

Hour figures are UNMEASURED estimates (see estimate_hours), good to ~2-3x until
the smoke job reports real per-task times (train_timing.json).
"""
from __future__ import annotations

import argparse
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.make_subset import build_subset, subset_dir  # noqa: E402
from scripts.model_dims import (DEFAULT_MODEL_KEY, MODEL_DIMS, relative_load,  # noqa: E402
                                relative_speed)
from scripts.run_experiment import DATASET_PATHS, DEFAULT_LR, run_key  # noqa: E402

RANK = 8
DEFAULT_TASKS = 5
SUBSET_SEED = 0
METHODS = ['vanilla', 'si_sd_replay']
MERGED_METHODS = ['merge', 'si_sd_replay_merge']
DATASET_ITEMS = {'symbol_qa': 100, 'llm_qa': 100, 'real_qa': 50}  # items per task upstream
SHORT = {'symbol_qa': 'sym', 'llm_qa': 'llm', 'real_qa': 'real'}
SCALES = {
    'mid': dict(n_tasks=DEFAULT_TASKS, items=None, seeds=None),
    'tiny': dict(n_tasks=DEFAULT_TASKS, items=6, seeds=[41, 42]),  # 5 x 6 = 30 items
}
ARMS = {  # name: (operator, rank, group_size, top_k)
    # dense LoRA: the base (r=8) and the active-rank controls (r=1, 2, 4)
    'add_r1': ('additive', 1, 1, 1),
    'add_r2': ('additive', 2, 1, 1),
    'add_r4': ('additive', 4, 1, 1),
    'add_r8': ('additive', RANK, 1, 1),
    # sparse: stored rank 8 split into groups of g; with top-1 the active rank is g
    'sparse_g1': ('sparse', RANK, 1, 1),   # 8 groups of rank 1
    'sparse_g2': ('sparse', RANK, 2, 1),   # 4 groups of rank 2
    'sparse_g4': ('sparse', RANK, 4, 1),   # 2 groups of rank 4
    'sparse_g8': ('sparse', RANK, 8, 1),   # one group: must equal add_r8 (parity check)
    'sparse_g2k2': ('sparse', RANK, 2, 2),  # 4 groups of rank 2, two active (active rank 4)
    'sparse_all': ('sparse', RANK, 2, RANK // 2),  # every group active: must equal add_r8
    # moment-gated r=8 (merged only), the spec's gate settings; compared with add_r8 merged
    'moment_r8': ('moment', RANK, 1, 1),
    # polynomial r=8 (shared): the spec's fixed lambda 0.25, and the explanatory relative-lambda
    # arm (square term rescaled to 0.25 x ||M||). Both compared with add_r8 in the same setting.
    'poly_r8': ('polynomial', RANK, 1, 1),
    'poly_rel_r8': ('polynomial', RANK, 1, 1),
}
# Settings beyond (operator, rank, group, top_k), per arm: passed to run_key and the job's env.
ARM_SETTINGS = {
    'poly_rel_r8': {'poly_mode': 'relative'},
}
TIERS = {
    # one anchored sparse run: GPU/driver check + teacher-adapter path + timings
    'smoke': dict(arms=['sparse_g2'], methods=['si_sd_replay'], seeds=[41], n_tasks=2),
    'parity': dict(arms=['add_r8', 'sparse_g8', 'sparse_all'], methods=['vanilla'], seeds=[41]),
    # the pilot gate: does a 6-item task get learned at all in 10 optimizer steps?
    'pilot': dict(arms=['add_r8'], methods=['vanilla'], seeds=[41]),
    # learning-rate sweep on dev tasks 50-54 (never reported on): two rates per arm, one seed.
    # add_r8 is the base's; add_r2 stands in for the dense controls and sparse_g2 for the sparse
    # family. Split the work with --arms.
    'lr': dict(arms=['add_r8', 'add_r2', 'sparse_g2'], methods=METHODS, seeds=[41],
               lrs=[5e-4, 1e-3], task_offset=50),
    # the base: additive r=8 in all four settings (shared and merged)
    'base': dict(arms=['add_r8'], methods=METHODS + MERGED_METHODS, seeds=[41, 42]),
    # the sparse rank sweep: groups of 1, 2, 4 (active rank 1, 2, 4) against dense r=1, 2, 4, 8
    'ranks': dict(arms=['add_r1', 'add_r2', 'add_r4', 'add_r8',
                        'sparse_g1', 'sparse_g2', 'sparse_g4'],
                  methods=METHODS, seeds=[41, 42]),
    # merged allocation: the base (r=8) and orthogonal r=8's parameter match (additive r=4).
    # Ranks are capped at 8, so there is no r=16 or r=32 control.
    'merged': dict(arms=['add_r4', 'add_r8'], methods=MERGED_METHODS, seeds=[41, 42]),
    # learning-rate sweep for merged-only operators, on dev tasks 50-54: moment-gated and the
    # merged base it is compared with, both tuned on merged runs (`lr` covers shared only).
    # Pick with: python scripts/pick_lr.py runs --methods merge si_sd_replay_merge
    'lr_merged': dict(arms=['add_r8', 'moment_r8'], methods=MERGED_METHODS, seeds=[41],
                      lrs=[5e-4, 1e-3], task_offset=50),
    # moment-gated r=8 in both merged settings; its primary comparison, additive r=8 merged,
    # comes from the `base` (or `merged`) tier. Pass the chosen rate with --lrs.
    'moment': dict(arms=['moment_r8'], methods=MERGED_METHODS, seeds=[41, 42]),
    # polynomial: one vanilla run to check the square term's size (scripts/poly_report.py on
    # its adapter) and the GPU path, then the shared settings against add_r8 from `base`, then
    # the relative-lambda arm (vanilla only, explanatory). The base's picked rates apply
    # (polynomial starts on the additive path: B = 0); pass them with --lrs per method.
    'poly_diag': dict(arms=['poly_r8'], methods=['vanilla'], seeds=[41]),
    'poly': dict(arms=['poly_r8'], methods=METHODS, seeds=[41, 42]),
    'poly_rel': dict(arms=['poly_rel_r8'], methods=['vanilla'], seeds=[41, 42]),
    # for a ~4 A100-hour allotment; add_r8 comes from the team's shared baselines
    'lean': dict(arms=['add_r2', 'sparse_g2'], methods=METHODS, seeds=[41, 42]),
    'minimum': dict(arms=['add_r2', 'add_r8', 'sparse_g2'], methods=METHODS,
                    seeds=[41, 42, 43]),
    'target': dict(arms=['add_r2', 'add_r4', 'add_r8', 'sparse_g2', 'sparse_g2k2'],
                   methods=METHODS, seeds=[41, 42, 43]),
}
SCALED_SEED_TIERS = {'lean', 'minimum', 'target', 'ranks', 'merged', 'base', 'moment',
                     'poly', 'poly_rel'}  # others keep their own seeds
PLATFORMS = {  # speed: hours on this hardware per full-A100 hour (a guess until measured)
    'clsp': dict(template='slurm/run_operator.sbatch', speed=1.0, max_hours=None),
    # A100 MIG 2g.20gb slice: 2 of 7 compute units (our reading of the name), 20 GB, 4 h cap
    'skipjack': dict(template='slurm/run_skipjack.sbatch', speed=3.5, max_hours=4),
    # UCLA Hoffman2 (Slurm), one full A100 per job (-C A100); campus jobs run up to 24 h
    'hoffman2': dict(template='slurm/run_hoffman2.sbatch', speed=1.0, max_hours=24),
}


# operator: (training-step multiplier, replay-generation multiplier, multiplier on evaluation
# generation while the adapter is live). All guesses until measured. Additive and sparse are
# plain small matmuls. Polynomial and moment-gated are factored (about additive). Multiplicative
# still builds a dense weight-sized update every forward, also at each decoding step.
# Orthogonal runs merged only, so its evaluation uses merged weights.
OPERATOR_COST = {
    'additive': (1.0, 1.0, 1.0),
    'sparse': (1.1, 1.0, 1.1),
    'polynomial': (1.1, 1.0, 1.1),
    'moment': (1.05, 1.0, 1.05),
    'orthogonal': (1.7, 2.0, 1.0),
    'hadamard': (2.5, 4.0, 4.0),
}


def estimate_hours(method, operator, n_tasks, items=100, model=DEFAULT_MODEL_KEY):
    """UNMEASURED A100 estimate (hours) for one run: model load + train + full eval.

    Per task: 10 epochs x ceil(items/8) steps at ~0.3 s. Anchored tasks (after
    the first) cost ~2.4x per step (teacher forward, replay batch, SI) plus a
    ~90 s replay generation of 300 samples that does NOT shrink with the data.
    Evaluation scores every checkpoint on the whole stream: per checkpoint ~20 s
    of model reload plus ~18 s per batch of up to 256 prompts. Merged methods
    add ~25 s per task to save an 8 GB checkpoint and evaluate merged weights.
    """
    step_m, gen_m, eval_m = OPERATOR_COST[operator]
    speed, load = relative_speed(model), relative_load(model)  # vs Qwen3-4B (guesses)
    merged = 'merge' in method
    step_h = math.ceil(items / 8) * 10 * 0.3 / 3600 * step_m * speed
    plain_task = step_h + 6 / 3600
    anchored_task = step_h * 2.4 + (90 * gen_m * speed + 8) / 3600
    anchored = 'replay' in method  # replay is what adds generation; vanilla/merge have none
    rest = anchored_task if anchored else plain_task
    train = plain_task + (n_tasks - 1) * rest
    if merged:
        train += n_tasks * 0.007 * load
    batches = math.ceil(n_tasks * items / 256)
    evaluate = n_tasks * (0.0055 * load
                          + 0.005 * batches * speed * (1.0 if merged else eval_m))
    return 0.07 * load + train + evaluate


def time_limit(hours, max_hours=None):
    """Cap a job at ~2.5x its estimate (min 1 h) so a stuck job cannot burn a budget.

    ``max_hours`` is the platform's own ceiling (Skipjack: 4 h)."""
    limit = max(1, math.ceil(hours * 2.5))
    if max_hours:
        limit = min(limit, max_hours)
    return f'{limit:02d}:00:00'


def jobs_for(tier, datasets=('symbol_qa',), scale='mid', n_tasks=None, items_per_task=None,
             lrs=None, seeds=None, methods=None, platform='clsp', model=DEFAULT_MODEL_KEY,
             arms=None):
    spec, sc, plat = TIERS[tier], SCALES[scale], PLATFORMS[platform]
    if tier == 'smoke':  # realistic timings: every item unless asked otherwise
        n, k = n_tasks or spec['n_tasks'], items_per_task
    else:
        n, k = n_tasks or sc['n_tasks'], items_per_task or sc['items']
    seed_list = seeds or (sc['seeds'] if tier in SCALED_SEED_TIERS else None) or spec['seeds']
    offset = spec.get('task_offset', 0)
    if offset and not k:
        raise ValueError(f'tier {tier!r} runs on dev tasks, which need a subset scale: use --scale tiny')
    chosen = [arm for arm in spec['arms'] if not arms or arm in arms]
    if not chosen:
        raise ValueError(f'none of {arms} is an arm of tier {tier!r} ({spec["arms"]})')
    jobs = []
    for dataset in datasets:
        avail = DATASET_ITEMS[dataset]
        k_eff = min(k, avail) if k else None
        for arm in chosen:
            operator, rank, group, top_k = ARMS[arm]
            extra = ARM_SETTINGS.get(arm, {})
            for method in methods or spec['methods']:
                for lr in lrs or spec.get('lrs') or [DEFAULT_LR]:
                    for seed in seed_list:
                        key = run_key(SimpleNamespace(
                            dataset=dataset, method=method, operator=operator, rank=rank,
                            placement='all', group_size=group, top_k=top_k, lr=lr,
                            seed=seed, n_tasks=n, items_per_task=k_eff,
                            model=MODEL_DIMS[model]['hf'], task_offset=offset, **extra))
                        env = {'DATASET': dataset, 'METHOD': method, 'OPERATOR': operator,
                               'RANK': rank, 'N_TASKS': n, 'SEED': seed,
                               'LR': format(lr, 'g')}
                        if operator == 'sparse':
                            env.update(GROUP_SIZE=group, TOP_K=top_k)
                        if 'poly_mode' in extra:
                            env['POLY_MODE'] = extra['poly_mode']
                        if 'poly_lambda' in extra:
                            env['POLY_LAMBDA'] = format(extra['poly_lambda'], 'g')
                        if k_eff:
                            env['ITEMS_PER_TASK'] = k_eff
                        if model != DEFAULT_MODEL_KEY:
                            env['MODEL'] = MODEL_DIMS[model]['hf']
                        if offset:
                            env['TASK_OFFSET'] = offset
                        if 'merge' in method:  # a merged run saves a full model every task
                            env['PRUNE_CHECKPOINTS'] = 1
                        est = estimate_hours(method, operator, n, k_eff or avail, model)
                        jobs.append({
                            'name': f'{SHORT[dataset]}-{arm}-{method}-s{seed}',
                            'dataset': dataset, 'arm': arm, 'method': method, 'seed': seed,
                            'n_tasks': n, 'items_per_task': k_eff, 'task_offset': offset, 'key': key,
                            'env': {name: str(v) for name, v in env.items()},
                            'est': est, 'platform': platform, 'template': plat['template'],
                            'hours_here': est * plat['speed'],
                            'fits': not plat['max_hours'] or est * plat['speed'] <= plat['max_hours'],
                            'time': time_limit(est * plat['speed'], plat['max_hours'])})
    return jobs


def sbatch_command(job, account=None):
    export = 'ALL,' + ','.join(f'{k}={v}' for k, v in job['env'].items())
    acct = ['-A', account] if account else []
    return ['sbatch', '-J', job['name'], *acct, f"--time={job['time']}",
            f'--export={export}', job['template']]


def is_done(job, output_root):
    return (Path(output_root) / job['key'] / 'results' / f"seed_{job['seed']}"
            / 'results.json').is_file()


def prebuild_subsets(jobs):
    """Build each needed subset once, before jobs start, so they do not race."""
    for dataset, n, k, offset in sorted({(j['dataset'], j['n_tasks'], j['items_per_task'],
                                          j['task_offset']) for j in jobs if j['items_per_task']}):
        src = ROOT / 'third_party' / 'compose-cl' / DATASET_PATHS[dataset]
        out = build_subset(src, subset_dir(dataset, n, k, SUBSET_SEED, ROOT / 'data_subsets', offset),
                           n, k, SUBSET_SEED, offset)
        print(f'subset ready: {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tier', choices=TIERS, required=True)
    p.add_argument('--scale', choices=SCALES, default='mid')
    p.add_argument('--datasets', nargs='+', default=['symbol_qa'],
                   choices=[*DATASET_ITEMS, 'all'])
    p.add_argument('--n-tasks', type=int, default=None,
                   help=f'task horizon (default: tier/scale setting, else {DEFAULT_TASKS})')
    p.add_argument('--items-per-task', type=int, default=None,
                   help='override the scale: use a stratified K items per task')
    p.add_argument('--lrs', type=float, nargs='+', default=None,
                   help=f'learning rates to run (default: {DEFAULT_LR:g})')
    p.add_argument('--seeds', type=int, nargs='+', default=None)
    p.add_argument('--output-root', type=Path, default=ROOT / 'runs')
    p.add_argument('--skip-done', action='store_true', help='skip runs with results.json')
    p.add_argument('--budget', type=float, default=None,
                   help='your A100-hour allotment; warns if estimate x1.5 exceeds it')
    p.add_argument('--platform', choices=PLATFORMS, default='clsp',
                   help='clsp: full A100s on the CLSP grid. skipjack: class partition, A100 MIG '
                        '2g.20gb slices (20 GB, ~3.5x slower, jobs capped at 4 h). hoffman2: UCLA '
                        'Hoffman2, one full A100 per job (24 h cap)')
    p.add_argument('--model', choices=MODEL_DIMS, default=DEFAULT_MODEL_KEY,
                   help='base model. Smaller models cost less and fit 20 GB more easily; the paper '
                        'and the Real-QA stream are for qwen3-4b (see README)')
    p.add_argument('--arms', nargs='+', choices=list(ARMS), default=None,
                   help='run only these arms of the tier, to split a tier between people '
                        '(run paths and settings are identical, so results combine)')
    p.add_argument('--methods', nargs='+', default=None,
                   help="run only these of the tier's training methods (e.g. vanilla), so methods "
                        'with different picked learning rates can be queued separately')
    p.add_argument('--account', default=os.environ.get('SBATCH_ACCOUNT'),
                   help='Slurm account (sbatch -A), needed where a user has several, e.g. '
                        'Hoffman2 pi_<PI>; default $SBATCH_ACCOUNT')
    p.add_argument('--submit', action='store_true', help='actually call sbatch')
    a = p.parse_args()

    datasets = list(DATASET_ITEMS) if 'all' in a.datasets else a.datasets
    jobs = jobs_for(a.tier, datasets, a.scale, a.n_tasks, a.items_per_task, a.lrs, a.seeds,
                    methods=a.methods, platform=a.platform, model=a.model, arms=a.arms)
    if a.skip_done:
        jobs = [j for j in jobs if not is_done(j, a.output_root)]
    for job in jobs:
        here = '' if a.platform == 'clsp' else f", ~{job['hours_here']:.1f} h on a {a.platform} slice"
        print(f"# {job['name']}: ~{job['est']:.2f} A100-h{here} (limit {job['time']})")
        print(shlex.join(sbatch_command(job, a.account)))
    too_long = [j['name'] for j in jobs if not j['fits']]
    if too_long:
        print(f'\nWARNING: {len(too_long)} job(s) are estimated to exceed the {a.platform} time cap '
              f'and would need --resume across jobs: {", ".join(too_long[:3])} ...')
    print()
    for dataset in datasets:
        sub = sum(j['est'] for j in jobs if j['dataset'] == dataset)
        print(f'  {dataset}: {sum(j["dataset"] == dataset for j in jobs)} job(s), ~{sub:.1f} A100-h')
    total = sum(j['est'] for j in jobs)
    print(f'{len(jobs)} job(s); estimated {total:.1f} A100-h '
          f'(~{total * 1.5:.1f} h with 50% contingency). UNMEASURED, +-2-3x.')
    if a.budget is not None:
        verdict = 'fits' if total * 1.5 <= a.budget else 'DOES NOT FIT'
        print(f'Budget {a.budget:g} A100-h: {verdict}.')
    if a.submit:
        prebuild_subsets(jobs)
        (ROOT / 'logs').mkdir(exist_ok=True)
        for job in jobs:
            subprocess.run(sbatch_command(job, a.account), check=True, cwd=ROOT)
    else:
        print('(print only; add --submit to queue them)')


if __name__ == '__main__':
    main()
