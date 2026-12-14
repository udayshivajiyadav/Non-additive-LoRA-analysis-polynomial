#!/usr/bin/env python3
"""Main results table: base (additive r = 8) against sparse decomposition, with rows kept in the
same place for every other operator so the team fills them in by running the same script.

    python scripts/results_table.py ROOT [ROOT ...] --out results/main_table

ROOTs are result trees (results from several full-A100 lanes may be listed together; when a cell is in
more than one tree the first wins; never pass MIG-slice results). Writes OUT.md and OUT.tex
(the .tex needs booktabs).

Protocol (docs/PROJECT_SPEC.md sections 6.3 and 6.5): primary metric is final retention (mean
accuracy on all 5 tasks after the last task). Each arm runs at the learning rate picked on the dev
tasks (scripts/grid_coverage.py PICKED_LR; an operator with no entry there, such as the reserved
rows, is read at 5e-4 until its owner adds the pick). Differences against the base are paired per
item (same dataset, seed, item). The seeds share their 30 questions per dataset, so the 180
item-by-seed pairs are 90 distinct questions seen twice; the interval therefore resamples
questions, with both seeds of a question kept together. Wins/ties/losses count the 180 pairs.
Nothing here picks a winner from one seed or one dataset.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from grid_coverage import PICKED_LR, family          # noqa: E402
from model_dims import lora_params, orthogonal_params  # noqa: E402

MODEL = 'qwen3-1.7b'
DATASETS = ('symbol_qa', 'llm_qa', 'real_qa')
DATASET_LABEL = {'symbol_qa': 'Symbol-QA', 'llm_qa': 'LLM-QA', 'real_qa': 'Real-QA'}
SEEDS = (41, 42)
CELL_RUNS = len(DATASETS) * len(SEEDS)
BOOT = 10_000
DEFAULT_LR = 5e-4

# arm = (label, operator, rank, group size or None, top_k or None)
BASE = ('Additive r = 8 (base)', 'additive', 8, None, None)
SPARSE = [(f'Sparse g = {g}, top-1', 'sparse', 8, g, 1) for g in (1, 2, 4)]
CONTROLS = [(f'Additive r = {r}', 'additive', r, None, None) for r in (1, 2, 4)]
# Several small groups at once: active rank g * top_k = 4, the same as sparse g = 4 and dense r = 4.
# The sparse router with load balancing on (manifest route_balance > 0): operator 'sparse_bal' here,
# so a balanced run never collides with the plain one; same g, top-1, read at the plain sparse rate.
SPARSE_BAL = [(f'Sparse g = {g}, top-1, balanced router', 'sparse_bal', 8, g, 1) for g in (1, 2, 4)]
SPARSE_COMBO = [('Sparse g = 2, top-2 (active rank 4)', 'sparse', 8, 2, 2)]
# Other operators. A row shows "-" until its runs are in the trees, then fills itself.
HADAMARD = ('Multiplicative / Hadamard (Ryan Binder)', 'hadamard', 8, None, None)
POLYNOMIAL = ('Polynomial (Uday Yadav)', 'polynomial', 8, None, None)
ORTHOGONAL = ('Orthogonal r = 8 (Manikrishneshwar Sasidhar)', 'orthogonal', 8, None, None)
MOMENT = ('Moment-gated (Joy Bhalla)', 'moment', 8, None, None)
ORTH_CONTROL = ('Additive r = 4 (parameter control for orthogonal)', 'additive', 4, None, None)

SHARED_METHODS = [('vanilla', 'Vanilla'), ('si_sd_replay', 'Anchored')]
MERGED_METHODS = [('merge', 'Vanilla, merged'), ('si_sd_replay_merge', 'Anchored, merged')]
OTHER_LR = {'merge': 1e-3, 'si_sd_replay_merge': 5e-4}   # the merged base at the rate that was not picked


def lr_for(method, operator, rank):
    return PICKED_LR.get((method, family(operator, rank)), DEFAULT_LR)


def n_params(operator, rank):
    return orthogonal_params(MODEL, rank) if operator == 'orthogonal' else lora_params(MODEL, rank)


SCALE_ITEMS = {'tiny': 6, 'mid': None}   # items_per_task in the manifest; mid runs use every item


def load_runs(roots, scale='tiny'):
    """{(dataset, method, operator, rank, group, top_k, seed, lr): run} for tiny-scale report runs."""
    runs = {}
    for root in roots:
        for man in sorted(Path(root).rglob('manifest.json')):
            m = json.loads(man.read_text())
            if (m.get('items_per_task') or None) != SCALE_ITEMS[scale] or m.get('task_offset') or m.get('n_tasks') != 5:
                continue
            res = man.parent / 'results' / f"seed_{m['seed']}" / 'results.json'
            if not res.is_file():
                continue
            sparse = m['operator'] == 'sparse'
            operator = 'sparse_bal' if sparse and m.get('route_balance') else m['operator']
            key = (m['dataset'], m['method'], operator, m['rank'],
                   m.get('group_size') if sparse else None, m.get('top_k') if sparse else None,
                   m['seed'], float(m.get('lr', DEFAULT_LR)))
            if key in runs:
                continue
            r = json.loads(res.read_text())
            last = max(e['after_task'] for e in r['detail_log'])
            items = {x['id']: bool(x['correct']) for e in r['detail_log'] if e['after_task'] == last
                     for x in e['results']}
            runs[key] = {'final': r['avg_final_accuracy'], 'forgetting': r['avg_forgetting'],
                         'immediate': r['avg_immediate_accuracy'], 'items': items,
                         'peak_mb': peak_mb(man.parent, m['seed'])}
    return runs


def peak_mb(run_dir, seed):
    log = run_dir / 'checkpoints' / f'seed_{seed}' / 'mem_log.jsonl'
    if not log.is_file():
        return None
    peaks = [json.loads(line).get('max_alloc_mb', 0) for line in log.read_text().splitlines() if line]
    return max(peaks) if peaks else None


def cells(runs, arm, method, lr=None):
    """The 6 (dataset, seed) runs of an arm under one method, dataset-major; None where missing."""
    _, op, rank, group, top_k = arm
    lr = lr if lr is not None else lr_for(method, op, rank)
    return [runs.get((ds, method, op, rank, group, top_k, seed, lr)) for ds in DATASETS for seed in SEEDS]


def paired_difference(arm_cells, base_cells, boot=BOOT, seed=0):
    """Arm minus base per item; datasets weigh equally, like the final-retention columns.

    The point estimate is the mean over datasets of the per-dataset mean difference, and the interval
    resamples questions within each dataset (both seeds of a question kept together) before averaging,
    so Real-QA (half the questions at mid scale) does not count half as much as the others."""
    by_question = {}
    for i, (a, b) in enumerate(zip(arm_cells, base_cells)):
        if a is None or b is None:
            continue
        for item, correct in a['items'].items():
            if item in b['items']:
                by_question.setdefault((i // len(SEEDS), item), []).append(int(correct) - int(b['items'][item]))
    if not by_question:
        return None
    rng = np.random.default_rng(seed)
    per_dataset, boots = [], []
    for ds in sorted({ds for ds, _ in by_question}):
        groups = [v for (d, _), v in by_question.items() if d == ds]
        sums = np.array([sum(v) for v in groups], dtype=float)
        counts = np.array([len(v) for v in groups], dtype=float)
        draw = rng.integers(0, len(sums), size=(boot, len(sums)))
        per_dataset.append(sums.sum() / counts.sum())
        boots.append(sums[draw].sum(axis=1) / counts[draw].sum(axis=1))
    lo, hi = np.percentile(np.mean(boots, axis=0), [2.5, 97.5])
    pairs = np.concatenate([np.array(v) for v in by_question.values()])
    return {'mean': float(np.mean(per_dataset)), 'lo': lo, 'hi': hi, 'n': int(pairs.size),
            'wins': int((pairs > 0).sum()), 'ties': int((pairs == 0).sum()), 'losses': int((pairs < 0).sum())}


def mean_of(cs, key):
    vals = [c[key] for c in cs if c is not None and c.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def pct(x):
    return '-' if x is None else f'{100 * x:.1f}'


def delta_cell(d):
    if d is None:
        return '-'
    star = '*' if d['lo'] > 0 or d['hi'] < 0 else ''
    return f"{100 * d['mean']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]{star}"


def wtl(d):
    return '-' if d is None else f"{d['wins']}/{d['ties']}/{d['losses']}"


def lr_text(lr):
    return f'{lr:.0e}'.replace('e-0', 'e-')


def partial(runs, arm, methods, lr_of=None):
    """' (vanilla n=5/6)'-style note when some but not all of an arm's runs exist under a method."""
    ns = [sum(c is not None for c in cells(runs, arm, m, lr_of(m) if lr_of else None)) for m, _ in methods]
    return ''.join(f' ({label.lower()} n={n}/{CELL_RUNS})' for (_, label), n in zip(methods, ns)
                   if 0 < n < CELL_RUNS)


def section(title, width):
    return ('section', [title] + [''] * (width - 1))


def retention_table(runs, methods, groups, show_lr=False):
    """Final retention, delta against the base at its picked rate, wins/ties/losses.

    A group entry is an arm, or (arm, {method: lr}) to read that arm at rates other than its pick;
    the delta is always against the base at the picked rate."""
    lr_head = f"LR ({' / '.join(label.lower() for _, label in methods)})"
    head = ['Arm', 'Stored / active rank', 'Trainable params'] + ([lr_head] if show_lr else [])
    for _, label in methods:
        head += [f'{label}: final retention (%)', 'Delta vs base, pp [95% CI]', 'W/T/L pairs']
    rows = []
    for title, entries in groups:
        rows.append(section(title, len(head)))
        for entry in entries:
            arm, lrmap = entry if len(entry) == 2 else (entry, None)
            _, op, rank, group, top_k = arm
            lr_of = lambda m, lrmap=lrmap, op=op, rank=rank: (lrmap or {}).get(m, lr_for(m, op, rank))  # noqa: E731
            empty = all(c is None for m, _ in methods for c in cells(runs, arm, m, lr_of(m)))
            row = [arm[0] + partial(runs, arm, methods, lr_of), f'{rank} / {group * top_k if group else rank}',
                   f'{n_params(op, rank) / 1e6:.2f}M']
            if show_lr:
                row.append('-' if empty else ' / '.join(lr_text(lr_of(m)) for m, _ in methods))
            for m, _ in methods:
                cs = cells(runs, arm, m, lr_of(m))
                if arm is BASE and not lrmap:
                    row += [pct(mean_of(cs, 'final')), 'reference', '-']
                else:
                    d = paired_difference(cs, cells(runs, BASE, m))
                    row += [pct(mean_of(cs, 'final')), delta_cell(d), wtl(d)]
            rows.append(('row', row))
    return head, rows


def same_rank_table(runs, methods, sparse_arms=SPARSE, dense_arms=CONTROLS):
    """Each sparse arm against dense additive at the same active rank (its control), paired per item.

    Sparse stores rank 8 and uses g components per step, so dense r = g spends the same compute per
    step with a smaller adapter; each arm runs at its own picked rate."""
    head = ['Sparse arm (active rank g)', 'Dense control']
    for m, label in methods:
        sparse_lr, dense_lr = lr_text(lr_for(m, 'sparse', 8)), lr_text(lr_for(m, 'additive', dense_arms[0][2]))
        head += [f'{label}: sparse (LR {sparse_lr}) %', f'dense (LR {dense_lr}) %', 'Delta, pp [95% CI]',
                 'W/T/L pairs']
    rows = []
    for sp in sparse_arms:
        dn = next(a for a in dense_arms if a[2] == sp[3] * sp[4])
        row = [sp[0] + partial(runs, sp, methods), dn[0] + partial(runs, dn, methods)]
        for m, _ in methods:
            sc, dc = cells(runs, sp, m), cells(runs, dn, m)
            d = paired_difference(sc, dc)
            row += [pct(mean_of(sc, 'final')), pct(mean_of(dc, 'final')), delta_cell(d), wtl(d)]
        rows.append(('row', row))
    return head, rows


def pair_table(runs, methods, pairs):
    """Arm A against arm B, each at its picked rate, paired per item (A minus B).

    For arms with the same active rank but a different structure, e.g. two groups of rank 2 against
    one group of rank 4: does spreading the active rank over several groups help?"""
    head = ['Arm A', 'Arm B']
    for _, label in methods:
        head += [f'{label}: A %', 'B %', 'A minus B, pp [95% CI]', 'W/T/L pairs']
    rows = []
    for a, b in pairs:
        row = [a[0] + partial(runs, a, methods), b[0] + partial(runs, b, methods)]
        for m, _ in methods:
            ac, bc = cells(runs, a, m), cells(runs, b, m)
            d = paired_difference(ac, bc)
            row += [pct(mean_of(ac, 'final')), pct(mean_of(bc, 'final')), delta_cell(d), wtl(d)]
        rows.append(('row', row))
    return head, rows


LR_CHECK = (5e-4, 1e-3)   # the two rates the base and the sparse arms were picked at


def lr_check_table(runs, methods, arms=None, lrs=LR_CHECK):
    """Every arm at both rates, against the base at the SAME rate, and against itself at the other rate.

    Tables 1 and 1b read each arm at its own picked rate, so where the base and a sparse arm were
    picked at different rates their difference mixes the arm with the rate. Here the rate is held
    fixed in the first two delta columns, and the last column is the rate's effect on the arm itself."""
    arms = arms or [BASE] + SPARSE
    lo, hi = lrs
    head = ['Arm']
    for m, label in methods:
        head += [f'{label} {lr_text(lo)} %', f'{label} {lr_text(hi)} %',
                 f'Delta vs base at {lr_text(lo)}, pp [95% CI]', f'Delta vs base at {lr_text(hi)}, pp [95% CI]',
                 f'Rate effect, {lr_text(hi)} minus {lr_text(lo)}, pp [95% CI]']
    rows = []
    for arm in arms:
        row = [arm[0]]
        for m, _ in methods:
            at_lo, at_hi = cells(runs, arm, m, lo), cells(runs, arm, m, hi)
            row += [pct(mean_of(at_lo, 'final')), pct(mean_of(at_hi, 'final'))]
            for cs, rate in ((at_lo, lo), (at_hi, hi)):
                row.append('reference' if arm is BASE else delta_cell(paired_difference(cs, cells(runs, BASE, m, rate))))
            row.append(delta_cell(paired_difference(at_hi, at_lo)))
        rows.append(('row', row))
    return head, rows


def seed_gap(cs):
    """Mean over datasets of |final retention of seed 41 - seed 42|, in points (None if any pair is missing).

    Resampling questions cannot see this: it is how far two training seeds of the same arm differ."""
    gaps = [abs(cs[2 * i]['final'] - cs[2 * i + 1]['final'])
            for i in range(len(DATASETS)) if cs[2 * i] is not None and cs[2 * i + 1] is not None]
    return float(np.mean(gaps)) if len(gaps) == len(DATASETS) else None


def secondary_table(runs, methods, arms):
    head = ['Arm']
    for _, label in methods:
        head += [f'{label}: forgetting (%)', 'immediate acquisition (%)', 'peak train GPU (GiB)', 'LR',
                 'seed gap (pp)']
    rows = []
    for arm in arms:
        row = [arm[0]]
        for m, _ in methods:
            cs = cells(runs, arm, m)
            peaks = [c['peak_mb'] for c in cs if c is not None and c['peak_mb']]
            row += [pct(mean_of(cs, 'forgetting')), pct(mean_of(cs, 'immediate')),
                    f'{max(peaks) / 1024:.1f}' if peaks else '-', lr_text(lr_for(m, arm[1], arm[2])),
                    pct(seed_gap(cs))]
        rows.append(('row', row))
    return head, rows


def dataset_table(runs, methods, arms):
    head = ['Arm'] + [f'{label}: {DATASET_LABEL[ds]}' for _, label in methods for ds in DATASETS]
    rows = []
    for arm in arms:
        row = [arm[0]]
        for m, _ in methods:
            cs = cells(runs, arm, m)
            row += [pct(mean_of(cs[2 * i:2 * i + 2], 'final')) for i in range(len(DATASETS))]
        rows.append(('row', row))
    return head, rows


def to_markdown(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join('---' for _ in head) + '|']
    for kind, cs in rows:
        out.append('| ' + ' | '.join([f'**{cs[0]}**'] + cs[1:] if kind == 'section' else cs) + ' |')
    return '\n'.join(out)


def tex_escape(s):
    for a, b in (('&', r'\&'), ('%', r'\%'), ('_', r'\_'), ('#', r'\#')):
        s = s.replace(a, b)
    return s


def to_latex(head, rows, caption, label):
    out = [r'\begin{table*}[t]', r'\centering', r'\small', rf"\begin{{tabular}}{{l{'r' * (len(head) - 1)}}}",
           r'\toprule', ' & '.join(tex_escape(h) for h in head) + r' \\', r'\midrule']
    for kind, cs in rows:
        if kind == 'section':
            out.append(rf'\multicolumn{{{len(head)}}}{{l}}{{\textbf{{{tex_escape(cs[0])}}}}} \\')
        else:
            out.append(' & '.join(tex_escape(c) for c in cs) + r' \\')
    return '\n'.join(out + [r'\bottomrule', r'\end{tabular}', rf'\caption{{{caption}}}',
                            rf'\label{{{label}}}', r'\end{table*}'])


NOTES = """\
Tiny scale: 5 tasks x 6 items per dataset (30 items), Qwen3-1.7B-Base, 3 datasets x 2 seeds
(41, 42) = 6 runs per cell. One metric is about +-9 points at 50% accuracy, so read the intervals,
not the means. Final retention is the mean accuracy on all 5 tasks after the last task. Delta is
arm minus base, paired per item (same dataset, seed, item). Both seeds see the same 30 questions
per dataset, so the 180 item-by-seed pairs are 90 distinct questions; the 95% interval resamples
those questions (10,000 draws, both seeds of a question kept together), and `*` marks an interval
that excludes zero. W/T/L counts pairs where the arm is right and the base wrong, both or neither
right, and the arm wrong and the base right. Each arm runs at the learning rate picked on the dev
tasks (Tables 2 and 4 list it); rows with no pick yet are read at 5e-4. The merged base was picked on
12 dev runs: vanilla merged 5e-4 (0.444 vs 0.411), anchored merged 1e-3 (0.589 vs 0.567; the margin is
barely past the 0.02 tie width and Symbol-QA prefers 5e-4), and Table 4's sensitivity row shows what
the other rate would have given. Anchored runs are not
bit-reproducible (same-cluster reruns change about 3% of generated answers), so a gap of a few
pairs is within run-to-run noise. Vanilla retention is close to the floor (a vanilla model that
keeps only the last task scores 20%), which is why Symbol-QA vanilla is 20.0 for every arm.
Table 1b compares each sparse arm with dense additive of the same active rank, its own control (six
comparisons, no multiplicity correction); a large gap against a dense low-rank anchored arm mostly
reflects that arm failing to learn the new task (see immediate acquisition in Table 2), not better
retention. Table 1d compares two groups of rank 2 (top-2) with one group of rank 4, the same active rank
(Table 1c, the rate check, is mid only: tiny sparse arms ran at their picked rates). Results come from full A100s; slice runs
are excluded. Rows for the other
operators show `-` until their runs are in the same result trees; each is compared with additive
r = 8 in its own allocation (shared or merged, spec section 6.3).\
"""

def combo_table(runs, methods):
    """Table 1d: two groups of rank 2 against one group of rank 4, the same active rank."""
    return ('Table 1d. Same active rank 4: two groups of rank 2 against one group of rank 4, sparse',
            pair_table(runs, methods, [(SPARSE_COMBO[0], SPARSE[2])]))


def build(runs, scale='tiny'):
    """[(title, (head, rows))] in report order; merged runs exist only at tiny scale."""
    shared_others = [HADAMARD, POLYNOMIAL]
    combo = SPARSE_COMBO                                    # run at both scales
    balanced = SPARSE_BAL if scale == 'mid' else []         # mid scale only
    all_shared = [BASE] + SPARSE + combo + balanced + CONTROLS + shared_others
    tables = [
        ('Table 1. Final retention, shared LoRA: base vs sparse decomposition',
         retention_table(runs, SHARED_METHODS,
                         [('Base', [BASE]), ('Sparse decomposition (stored rank 8)', SPARSE + combo + balanced),
                          ('Controls: dense additive at the same active rank', CONTROLS),
                          ('Other operators (same protocol, filled when run)', shared_others)])),
        ('Table 1b. Sparse decomposition vs dense additive at the same active rank',
         same_rank_table(runs, SHARED_METHODS, SPARSE + combo + balanced)),
        ('Table 2. Secondary metrics, shared LoRA', secondary_table(runs, SHARED_METHODS, all_shared)),
        ('Table 3. Final retention per dataset (mean of 2 seeds), shared LoRA',
         dataset_table(runs, SHARED_METHODS, all_shared)),
        ('Table 4. Final retention, merged LoRA per task',
         retention_table(runs, MERGED_METHODS,
                         [('Base, merged LoRA per task (rate picked on dev tasks)', [BASE]),
                          ('Sensitivity: the base at the rate that was not picked (not used for any comparison)',
                           [(BASE, OTHER_LR)]),
                          ('Other operators (same protocol, filled when run)',
                           [HADAMARD, POLYNOMIAL, ORTHOGONAL, MOMENT, ORTH_CONTROL])],
                         show_lr=True)),
    ]
    if scale == 'tiny':
        tables.insert(2, combo_table(runs, SHARED_METHODS))   # vanilla and anchored; Table 1c is mid only
        return tables
    mid = tables[:-1]                                 # merged runs exist only at tiny scale
    mid.insert(2, ('Table 1c. Learning-rate check, anchored: each arm at both rates, base compared at the same rate',
                   lr_check_table(runs, SHARED_METHODS[1:])))
    mid.insert(3, combo_table(runs, SHARED_METHODS[1:]))
    mid.insert(4, ('Table 1e. Load-balanced router against the plain router at the same g, anchored',
                   pair_table(runs, SHARED_METHODS[1:], list(zip(SPARSE_BAL, SPARSE)))))
    return mid


NOTES_MID = """\
Mid scale: 5 tasks, every item of each task (100, 100 and 50 test items per task for Symbol-QA,
LLM-QA and Real-QA, so 500 + 500 + 250 = 1,250 questions per seed), Qwen3-1.7B-Base, 3 datasets x
2 seeds (41, 42) = 6 runs per cell. Final retention is the mean accuracy on all 5 tasks after the
last task. Delta is arm minus base, paired per item (same dataset, seed, item). Both seeds see the
same questions, so the 2,500 item-by-seed pairs are 1,250 distinct questions; the 95% interval
resamples those questions (10,000 draws, both seeds of a question kept together), and `*` marks an
interval that excludes zero. That interval measures test-set noise only. With 2 seeds, the
run-to-run variation of training is not in it, so it understates the total uncertainty; the seed gap
column in Table 2 shows how far two seeds of the same arm differ, and a difference smaller than
that is not evidence of an effect. W/T/L counts pairs where the arm is right and the base wrong,
both or neither right, and the arm wrong and the base right. Each arm runs at the learning rate
picked on the tiny dev tasks (Table 2 lists it); that pick was made at 10 optimizer steps per task
and mid scale has about 130, so it may not be the best rate here. Table 1c checks that for the
anchored arms: it reads the base and each sparse arm at both rates, compares each sparse arm with
the base at the same rate, and shows the effect of the rate on each arm. It is a sensitivity check,
not a re-pick: the rates in Tables 1 to 3 stay the ones chosen on the dev tasks, because choosing
them again from these test results would tune on the test set. Anchored runs are not
bit-reproducible (same-cluster reruns change about 3% of generated answers). Table 1b compares each
sparse arm with dense additive of the same active rank, its own control (seven comparisons, no
multiplicity correction). The arm "g = 2, top-2" activates two groups of rank 2 per token (active
rank 4); it was run at mid scale only, anchored only, at the anchored sparse rate (1e-3), and Table
1d sets it against sparse g = 4 (one group of rank 4, the same active rank). A large gap against a dense low-rank anchored arm can reflect that arm
failing to learn the new task (see immediate acquisition in Table 2), not better retention.
Results come from full A100s; slice runs are excluded. Rows for the other operators show `-` until their runs
are in the same result trees.\
"""

LATEX_TABLES = {'Table 1.': 'tab:base-vs-sparse', 'Table 1b.': 'tab:sparse-vs-dense',
                'Table 1c.': 'tab:lr-check', 'Table 1d.': 'tab:sparse-combo', 'Table 1e.': 'tab:balanced-router', 'Table 4.': 'tab:merged-base'}   # the tables the paper takes; the rest stay in the .md


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('roots', nargs='+')
    p.add_argument('--scale', choices=sorted(SCALE_ITEMS), default='tiny',
                   help='tiny: 6 items per task; mid: every item (reads only runs of that scale)')
    p.add_argument('--out', default=None, help='default results/main_table (tiny) or results/main_table_mid')
    a = p.parse_args()
    out = Path(a.out or ('results/main_table' if a.scale == 'tiny' else f'results/main_table_{a.scale}'))
    runs = load_runs(a.roots, a.scale)
    tables = build(runs, a.scale)
    md = [f'# Base vs sparse decomposition ({a.scale} scale)', '']
    for title, (head, rows) in tables:
        md += [f'### {title}', '', to_markdown(head, rows), '']
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.md').write_text('\n'.join(md + ['---', '', NOTES if a.scale == 'tiny' else NOTES_MID, '']))
    key = lambda title: ' '.join(title.split(' ', 2)[:2])   # 'Table 1b.' from 'Table 1b. Sparse ...'  # noqa: E731
    suffix = '' if a.scale == 'tiny' else f'-{a.scale}'
    tex = [to_latex(*table, caption=title.split('. ', 1)[1] + f' ({a.scale} scale).', label=LATEX_TABLES[key(title)] + suffix)
           for title, table in tables if key(title) in LATEX_TABLES]
    out.with_suffix('.tex').write_text('\n\n'.join(tex) + '\n')
    print(f'{len(runs)} {a.scale}-scale runs read -> {out.with_suffix(".md")}, {out.with_suffix(".tex")}')


if __name__ == '__main__':
    main()
