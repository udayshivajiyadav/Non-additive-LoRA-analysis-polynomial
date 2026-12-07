#!/usr/bin/env python3
"""Use ComposeCL's official train/eval scripts without changing its internals.

Examples from repo root:
    python scripts/run_experiment.py --method vanilla --operator additive --n-tasks 10 --dry-run
    python scripts/run_experiment.py --method si_sd_replay_merge --operator polynomial --n-tasks 10
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPSTREAM = ROOT / 'third_party' / 'compose-cl'
DATASET_PATHS = {
    'symbol_qa': 'data/synthetic_qa/symbol_qa',
    'llm_qa': 'data/synthetic_qa/llm_qa',
    'real_qa': 'data/real_qa/qwen3_4b_base',
}
OPERATORS = ('additive', 'hadamard', 'polynomial', 'orthogonal',
             'moment', 'sparse', 'norm_preserving')
TARGETS = {
    'all': 'q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj',
    'attention': 'q_proj,k_proj,v_proj,o_proj',
    'mlp': 'gate_proj,up_proj,down_proj',
}
DEFAULT_LR = 5e-4  # the paper's setting; tune per operator, do not assume it transfers
DEFAULT_MODEL = 'Qwen/Qwen3-4B-Base'  # the paper's backbone; the Real-QA stream was built for it
# Moment-gate settings (the project spec's formula). Kept here, not imported from
# adapter_ops, so the runner and planner work without torch installed.
MOMENT_DEFAULTS = {'moment_beta': 0.95, 'moment_penalty': 0.5, 'moment_floor': 0.05,
                   'moment_normalize': False}

# Polynomial settings (spec: lambda 0.25, fixed). Kept here, like MOMENT_DEFAULTS, so the
# runner and planner work without torch installed.
POLY_DEFAULTS = {'poly_lambda': 0.25, 'poly_mode': 'fixed'}
POLY_MODES = ('fixed', 'relative')

try:
    from scripts.make_subset import build_subset, subset_dir
except ModuleNotFoundError:  # run as `python scripts/run_experiment.py`
    from make_subset import build_subset, subset_dir


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream', type=Path, default=DEFAULT_UPSTREAM)
    p.add_argument('--dataset', choices=DATASET_PATHS, default='symbol_qa')
    p.add_argument('--method', default='vanilla',
                   help='ComposeCL official tag, e.g. vanilla, merge, si_sd_replay_merge, si_sd_replay')
    p.add_argument('--operator', choices=OPERATORS, default='additive')
    p.add_argument('--rank', type=int, default=32)
    p.add_argument('--alpha', type=int, default=None, help='default 2*rank')
    p.add_argument('--placement', choices=TARGETS, default='all')
    p.add_argument('--n-tasks', type=int, default=10)
    p.add_argument('--items-per-task', type=int, default=None,
                   help='train/test on a stratified subset of K items per task (default: all '
                        'items). The subset is built once into data_subsets/ and is identical '
                        'for every method and seed. Retention is then measured on only '
                        'n-tasks x K items, so differences between methods are very noisy.')
    p.add_argument('--subset-seed', type=int, default=0,
                   help='seed for choosing the subset (keep fixed across methods)')
    p.add_argument('--task-offset', type=int, default=0,
                   help='skip this many tasks first, so learning-rate tuning runs on tasks we do '
                        'not report on (for example 50). Needs --items-per-task.')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=DEFAULT_LR,
                   help='AdamW learning rate (paper: 5e-4). Operators with a different '
                        'update scale need their own value; non-default values get '
                        'their own run directory.')
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--stage', choices=['train', 'evaluate', 'all'], default='all')
    p.add_argument('--output-root', type=Path, default=ROOT/'runs')
    p.add_argument('--model', default=DEFAULT_MODEL,
                   help='Hugging Face id of the base model (e.g. Qwen/Qwen3-1.7B-Base). '
                        'Non-default models get their own run directory.')
    p.add_argument('--poly-lambda', type=float, default=POLY_DEFAULTS['poly_lambda'],
                   help='polynomial: weight of the elementwise square term (spec: 0.25, fixed)')
    p.add_argument('--poly-mode', choices=POLY_MODES, default=POLY_DEFAULTS['poly_mode'],
                   help='polynomial: "fixed" is the spec (W + M + lambda M*M). "relative" (explanatory '
                        'arm) rescales the square term to lambda times the norm of M, so it is not '
                        'negligible when the entries of M are small')
    p.add_argument('--group-size', type=int, default=2)
    p.add_argument('--top-k', type=int, default=1)
    p.add_argument('--route-balance', type=float, default=0.0,
                   help='sparse only: load-balance the router with a per-group bias moved by this step each '
                        'training forward (0 = off, the specified router; 0.002 is the planned setting)')
    p.add_argument('--moment-beta', type=float, default=MOMENT_DEFAULTS['moment_beta'],
                   help='moment-gated: EMA decay of component strength (spec: 0.95)')
    p.add_argument('--moment-penalty', type=float, default=MOMENT_DEFAULTS['moment_penalty'],
                   help='moment-gated: weight on std/mean in the gate (spec: 0.5)')
    p.add_argument('--moment-floor', type=float, default=MOMENT_DEFAULTS['moment_floor'],
                   help='moment-gated: lower clamp of a gate (spec: 0.05)')
    p.add_argument('--moment-normalize', action='store_true',
                   help='moment-gated ablation: rescale gates to average 1, so they move weight '
                        'between components instead of shrinking all of them')
    p.add_argument('--final-only', action='store_true',
                   help='score only the final checkpoint (upstream --final_only). Use for '
                        'long horizons: full evaluation scores every checkpoint on the whole '
                        'stream and grows quadratically; this gives final retention only, '
                        'not the accuracy matrix, forgetting, or memory half-life.')
    p.add_argument('--prune-checkpoints', action='store_true',
                   help='after scoring, keep only the final task checkpoint (upstream '
                        '--prune_checkpoints). A merged run saves a full model every task, so '
                        'this cuts its disk use from n-tasks models to one; the accuracy matrix '
                        'is already computed by then.')
    p.add_argument('--drop-merged-models', action='store_true',
                   help='after scoring, delete the full models a merged-LoRA run saved (the '
                        'accuracy matrix and logs stay). Even pruned, each merged run leaves a '
                        '~3.3 GB model; a small home quota cannot hold two dozen of them. '
                        'Adapter-only runs are untouched. A dropped run cannot be re-scored.')
    p.add_argument('--dry-run', action='store_true')
    return p


def validate(a, method_flags):
    if a.rank < 1 or a.n_tasks < 1 or a.epochs < 1:
        raise ValueError('rank, n-tasks and epochs must be positive')
    if getattr(a, 'items_per_task', None) is not None and a.items_per_task < 1:
        raise ValueError('items-per-task must be positive')
    if getattr(a, 'task_offset', 0) and not getattr(a, 'items_per_task', None):
        raise ValueError('task-offset needs items-per-task (dev tasks are built as a subset)')
    merge = '--merge_lora_per_task' in method_flags
    if a.operator in ('orthogonal', 'moment') and not merge:
        raise ValueError(f'{a.operator} currently requires a merged-LoRA method '
                         '(prototype state/serialization is not implemented for shared LoRA)')
    if a.operator == 'sparse' and merge:
        raise ValueError('Input-dependent sparse routing cannot be statically merged; use shared LoRA')
    changed = [k for k, v in MOMENT_DEFAULTS.items() if getattr(a, k, v) != v]
    if changed and a.operator != 'moment':
        raise ValueError(f'{", ".join(changed)} only apply to the moment operator')
    changed = [k for k, v in POLY_DEFAULTS.items() if getattr(a, k, v) != v]
    if changed and a.operator != 'polynomial':
        raise ValueError(f'{", ".join(changed)} only apply to the polynomial operator')
    if a.operator == 'moment':
        if not 0.0 <= getattr(a, 'moment_beta', 0.95) < 1.0:
            raise ValueError('moment-beta must be in [0, 1)')
        if getattr(a, 'moment_penalty', 0.5) < 0:
            raise ValueError('moment-penalty must be non-negative')
        if not 0.0 < getattr(a, 'moment_floor', 0.05) <= 1.0:
            raise ValueError('moment-floor must be in (0, 1]')
    if a.operator == 'sparse':
        if a.rank % a.group_size != 0:
            raise ValueError('rank must be divisible by group size')
        if not 1 <= a.top_k <= a.rank // a.group_size:
            raise ValueError('top-k out of bounds')
    if getattr(a, 'route_balance', 0.0):
        if a.operator != 'sparse':
            raise ValueError('route-balance applies to the sparse operator only')
        if not 0.0 < a.route_balance <= 0.1:
            raise ValueError('route-balance must be in (0, 0.1]')
    if '--olora' in method_flags and a.operator != 'additive':
        raise ValueError('Official O-LoRA uses custom linear layers and is not compatible with this PEFT bridge')
    if '--merge_lora_osrm' in method_flags and a.operator != 'additive':
        raise ValueError('Sequential OSRM is reserved for unchanged paper baselines')


def poly_suffix(a):
    """'' for the spec's setting (lambda 0.25, fixed), else e.g. '_lam1' or '_lam0.25_rel'."""
    lam = getattr(a, 'poly_lambda', POLY_DEFAULTS['poly_lambda'])
    relative = getattr(a, 'poly_mode', 'fixed') == 'relative'
    if lam == POLY_DEFAULTS['poly_lambda'] and not relative:
        return ''
    return f'_lam{lam:g}' + ('_rel' if relative else '')


def moment_suffix(a):
    """'' for the spec's gate settings, else e.g. '_mb0.9_mp1_mnorm'."""
    suffix = ''
    for key, tag in (('moment_beta', 'mb'), ('moment_penalty', 'mp'), ('moment_floor', 'mf')):
        value = getattr(a, key, MOMENT_DEFAULTS[key])
        if value != MOMENT_DEFAULTS[key]:
            suffix += f'_{tag}{value:g}'
    if getattr(a, 'moment_normalize', False):
        suffix += '_mnorm'
    return suffix


def run_key(a):
    """Output sub-path for a run.

    Anything that changes the experiment must change the path, or a sweep
    (sparse top-1 vs top-2, two learning rates) silently overwrites itself.
    """
    model = getattr(a, 'model', DEFAULT_MODEL)
    variant = '' if model == DEFAULT_MODEL else '_' + model.split('/')[-1].lower()
    variant += f'_T{a.n_tasks}'  # a 2-task smoke run must not share a directory with a 5-task run
    if getattr(a, 'items_per_task', None):
        variant += f'_n{a.items_per_task}'
    if getattr(a, 'task_offset', 0):
        variant += f'_o{a.task_offset}'  # dev tasks never share a directory with report runs
    if a.operator == 'sparse':
        variant += f'_g{a.group_size}k{a.top_k}'
        if getattr(a, 'route_balance', 0.0):
            variant += f'_bal{a.route_balance:g}'  # a balanced router never shares a directory with the plain one
    if a.operator == 'moment':  # non-default gate settings never share the spec's directory
        variant += moment_suffix(a)
    if a.operator == 'polynomial':  # a lambda sweep or relative mode never overwrites the spec's runs
        variant += poly_suffix(a)
    if a.lr != DEFAULT_LR:
        variant += f'_lr{a.lr:g}'
    return (f'{a.dataset}/{a.method}/{a.operator}/'
            f'r{a.rank}_{a.placement}{variant}/seed_{a.seed}')


def commands(a, upstream):
    sys.path.insert(0, str(upstream))
    try:
        from experiments.methods import paper_methods
        registry = paper_methods(a.dataset)
    finally:
        sys.path.remove(str(upstream))
    if a.method not in registry:
        raise ValueError(f'unknown paper method: {a.method}. Known: {sorted(registry)}')
    flags = registry[a.method]
    validate(a, flags)
    alpha = a.alpha if a.alpha is not None else 2*a.rank
    out = a.output_root.resolve() / run_key(a)
    subset_k = getattr(a, 'items_per_task', None)
    data_dir = (subset_dir(a.dataset, a.n_tasks, subset_k, a.subset_seed, ROOT / 'data_subsets',
                           getattr(a, 'task_offset', 0))
                if subset_k else upstream/DATASET_PATHS[a.dataset])
    checkpoint_parent = out/'checkpoints'
    result_parent = out/'results'
    common = [
        '--model', a.model, '--data_dir', str(data_dir),
        '--n_tasks', str(a.n_tasks), '--seed', str(a.seed),
        '--lr',format(a.lr,'g'), '--epochs',str(a.epochs), '--batch_size','8',
        '--grad_accum','1', '--max_seq_len','384',
        '--lora_r',str(a.rank), '--lora_alpha',str(alpha), '--lora_dropout','0.05',
        '--lora_target_modules', TARGETS[a.placement],
        '--weight_decay','0.01','--warmup_frac','0.05','--boxed_answers',
    ]
    train = [sys.executable, str(upstream/'train.py'), *common,
             '--output_dir',str(checkpoint_parent),*flags]
    evaluate = [sys.executable,str(upstream/'evaluate.py'),
                '--model',a.model,'--data_dir',str(data_dir),
                '--checkpoint_dir',str(checkpoint_parent),
                '--output_dir',str(result_parent),
                '--n_tasks',str(a.n_tasks),'--seed',str(a.seed),
                '--gen_batch_size','256','--max_new_tokens','256','--boxed_answers']
    if '--replay_token' in flags:
        evaluate.append('--replay_token')
    if a.final_only:
        evaluate.append('--final_only')
    if a.prune_checkpoints:
        evaluate.append('--prune_checkpoints')
    # No automatic checkpoint pruning; retain trajectory for diagnostic plots.
    metadata = {
        'paper':'arXiv:2609.06986', 'upstream_revision_expected':
        '6139ba35d8fe14a21a0a7ec8ebfa15e0ddd3df30',
        'dataset':a.dataset,'method':a.method,'operator':a.operator,
        'rank':a.rank,'alpha':alpha,'placement':a.placement,
        'n_tasks':a.n_tasks,'epochs':a.epochs,'seed':a.seed,'lr':a.lr,
        'flags':flags,'target_modules':TARGETS[a.placement],
        'poly_lambda':a.poly_lambda, 'poly_mode':getattr(a, 'poly_mode', 'fixed'),
        'group_size':a.group_size,'top_k':a.top_k,
        **({'route_balance': a.route_balance} if getattr(a, 'route_balance', 0.0) else {}),
        **({k: getattr(a, k, v) for k, v in MOMENT_DEFAULTS.items()}
           if a.operator == 'moment' else {}),
        'final_only': a.final_only, 'prune_checkpoints': a.prune_checkpoints,
        'items_per_task': subset_k, 'subset_seed': a.subset_seed if subset_k else None,
        'task_offset': getattr(a, 'task_offset', 0), 'model': a.model,
        'data_dir': str(data_dir),
        'not_paper_method': a.operator != 'additive',
    }
    return train,evaluate,out,metadata


def operator_env(a, out):
    """Extra environment for the bridge: moment-gate settings and where to log gates, or the sparse
    router's balancing step. It goes to the train AND the evaluate process, which reloads checkpoints
    and must route the way training did; it is always set for sparse, so a stray value in the shell
    cannot switch balancing on."""
    if a.operator == 'sparse':
        return {'COMPOSE_ROUTE_BALANCE': format(getattr(a, 'route_balance', 0.0), 'g')}
    if a.operator != 'moment':
        return {}
    return {
        'COMPOSE_MOMENT_BETA': format(a.moment_beta, 'g'),
        'COMPOSE_MOMENT_PENALTY': format(a.moment_penalty, 'g'),
        'COMPOSE_MOMENT_FLOOR': format(a.moment_floor, 'g'),
        'COMPOSE_MOMENT_NORMALIZE': '1' if a.moment_normalize else '0',
        # gate_stats.jsonl (one line per merged task) sits beside the checkpoints
        'COMPOSE_STATS_DIR': str(out / 'checkpoints'),
    }


def drop_merged_models(out, seed):
    """Delete a scored merged run's full models (after_task_*); refuse if it was not scored."""
    if not (out/'results'/f'seed_{seed}'/'results.json').is_file():
        raise SystemExit('refusing to drop models: no results.json was written')
    for model_dir in sorted((out/'checkpoints'/f'seed_{seed}').glob('after_task_*')):
        shutil.rmtree(model_dir)
        print(f'dropped merged model {model_dir}')


def main():
    a = parser().parse_args()
    upstream = a.upstream.resolve()
    if not (upstream/'experiments'/'methods.py').is_file():
        raise SystemExit('Official ComposeCL not found. First run: bash scripts/bootstrap_upstream.sh')
    train,evaluate,out,meta = commands(a, upstream)
    if a.items_per_task:
        if a.dry_run:
            print(f"SUBSET (built at launch, seed {a.subset_seed}): {meta['data_dir']}")
        else:
            build_subset(upstream/DATASET_PATHS[a.dataset], Path(meta['data_dir']),
                         a.n_tasks, a.items_per_task, a.subset_seed, a.task_offset)
    env = os.environ.copy()
    existing = env.get('PYTHONPATH','')
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT/'hooks'),str(ROOT),str(upstream),existing])
    env.update({
        'COMPOSE_LORA_OPERATOR':a.operator,
        'COMPOSE_POLY_LAMBDA':str(a.poly_lambda),
        'COMPOSE_POLY_MODE':getattr(a, 'poly_mode', 'fixed'),
        'COMPOSE_GROUP_SIZE':str(a.group_size),
        'COMPOSE_TOP_K':str(a.top_k),
        'TOKENIZERS_PARALLELISM':'false',
    })
    env.update(operator_env(a, out))
    print('RUN:', out)
    if a.dataset == 'real_qa' and a.model != DEFAULT_MODEL:
        print(f'NOTE: the Real-QA stream was filtered against {DEFAULT_MODEL}; it is not '
              f're-filtered for {a.model}.')
    for stage,command in [('train',train),('evaluate',evaluate)]:
        if a.stage not in (stage,'all'):
            continue
        print('$',shlex.join(command),flush=True)
        if not a.dry_run:
            out.mkdir(parents=True,exist_ok=True)
            (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
            t0=time.monotonic()
            subprocess.run(command,cwd=upstream,env=env,check=True)
            with (out/'stages.jsonl').open('a') as f:
                f.write(json.dumps({'stage':stage,'wall_seconds':time.monotonic()-t0})+'\n')
    if a.dry_run:
        print('DRY RUN ONLY: no training/evaluation executed')
    elif a.drop_merged_models and '--merge_lora_per_task' in meta['flags'] and a.stage == 'all':
        drop_merged_models(out, a.seed)

if __name__=='__main__':
    main()
