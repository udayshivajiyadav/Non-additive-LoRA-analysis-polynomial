"""Polynomial operator: relative-lambda mode, run keys, planner arms, the report script."""
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from adapter_ops.operators import (adapter_delta, low_rank_fro_norm, polynomial_factors,
                                   polynomial_forward, polynomial_square_coef)
from scripts.make_grid import DATASET_ITEMS, jobs_for
from scripts.run_experiment import parser, poly_suffix, run_key, validate


def factors(r=8, n_in=24, n_out=20, seed=0, b_scale=0.1):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(r, n_in, generator=g, dtype=torch.float64)
    B = torch.randn(n_out, r, generator=g, dtype=torch.float64) * b_scale
    return A, B


def test_lambda_zero_is_additive_in_both_modes():
    A, B = factors()
    x = torch.randn(3, 5, A.shape[1], dtype=torch.float64)
    additive = F.linear(F.linear(x, A), B) * 2.0
    for mode in ('fixed', 'relative'):
        torch.testing.assert_close(polynomial_forward(x, A, B, 2.0, 0.0, mode), additive)


def test_fixed_mode_unchanged_from_the_original_formula():
    A, B = factors()
    W = torch.zeros(B.shape[0], A.shape[1], dtype=torch.float64)
    m = 2.0 * (B @ A)
    torch.testing.assert_close(adapter_delta(W, A, B, 2.0, 'polynomial'), m + 0.25 * m.square())


def test_factored_norm_matches_dense():
    A, B = factors()
    torch.testing.assert_close(low_rank_fro_norm(A, B), (B @ A).norm())
    A2, B2 = polynomial_factors(A, B)
    torch.testing.assert_close(B2 @ A2, (B @ A).square())


def test_relative_square_term_is_lambda_times_linear_norm():
    A, B = factors()
    W = torch.zeros(B.shape[0], A.shape[1], dtype=torch.float64)
    m = 2.0 * (B @ A)
    delta = adapter_delta(W, A, B, 2.0, 'polynomial', polynomial_lambda=0.3,
                          polynomial_mode='relative')
    torch.testing.assert_close((delta - m).norm() / m.norm(),
                               torch.tensor(0.3, dtype=torch.float64))


@pytest.mark.parametrize('b_scale', [1e-1, 1e-4])
def test_relative_factored_forward_equals_dense(b_scale):
    A, B = factors(b_scale=b_scale)
    W = torch.zeros(B.shape[0], A.shape[1], dtype=torch.float64)
    x = torch.randn(4, A.shape[1], dtype=torch.float64)
    dense = F.linear(x, adapter_delta(W, A, B, 2.0, 'polynomial', polynomial_lambda=0.25,
                                      polynomial_mode='relative'))
    torch.testing.assert_close(polynomial_forward(x, A, B, 2.0, 0.25, 'relative'), dense)


def test_relative_keeps_the_square_term_visible_when_m_is_small():
    """The reason for the mode: with small entries the fixed term vanishes, the relative one not."""
    A, B = factors(b_scale=1e-5)
    W = torch.zeros(B.shape[0], A.shape[1], dtype=torch.float64)
    m = 2.0 * (B @ A)
    fixed = adapter_delta(W, A, B, 2.0, 'polynomial')
    relative = adapter_delta(W, A, B, 2.0, 'polynomial', polynomial_mode='relative')
    assert (fixed - m).norm() / m.norm() < 1e-3
    assert (relative - m).norm() / m.norm() == pytest.approx(0.25)


def test_relative_is_safe_and_additive_at_zero_init():
    A, _ = factors()
    B = torch.zeros(20, A.shape[0], dtype=torch.float64, requires_grad=True)
    assert polynomial_square_coef(A, B, 2.0, 0.25, 'relative') == 0.0
    x = torch.randn(3, A.shape[1], dtype=torch.float64)
    y = polynomial_forward(x, A, B, 2.0, 0.25, 'relative')
    assert torch.isfinite(y).all() and not y.abs().any()
    y.sum().backward()
    assert torch.isfinite(B.grad).all() and B.grad.abs().sum() > 0


def test_relative_ratio_carries_no_gradient():
    A, B = factors()
    A.requires_grad_(True)
    coef = polynomial_square_coef(A, B, 2.0, 0.25, 'relative')
    assert isinstance(coef, float)


def test_unknown_mode_raises():
    A, B = factors()
    with pytest.raises(ValueError):
        polynomial_square_coef(A, B, 1.0, 0.25, 'cubic')


def ns(**kw):
    base = dict(dataset='symbol_qa', method='vanilla', operator='polynomial', rank=8,
                placement='all', n_tasks=5, lr=5e-4, seed=41, group_size=1, top_k=1)
    base.update(kw)
    return SimpleNamespace(**base)


def test_spec_setting_keeps_the_old_run_key():
    assert poly_suffix(ns()) == ''
    assert poly_suffix(ns(poly_lambda=0.25, poly_mode='fixed')) == ''
    assert run_key(ns()) == run_key(ns(poly_lambda=0.25, poly_mode='fixed'))


def test_lambda_and_mode_get_their_own_run_directory():
    keys = {run_key(ns(poly_lambda=lam, poly_mode=mode))
            for lam in (0.25, 1.0) for mode in ('fixed', 'relative')}
    assert len(keys) == 4
    assert '_lam1/' in run_key(ns(poly_lambda=1.0))
    assert '_lam0.25_rel/' in run_key(ns(poly_mode='relative'))


def test_poly_settings_rejected_for_other_operators():
    a = parser().parse_args(['--operator', 'additive', '--poly-mode', 'relative'])
    with pytest.raises(ValueError, match='polynomial'):
        validate(a, [])
    validate(parser().parse_args(['--operator', 'polynomial', '--poly-mode', 'relative']), [])


def test_poly_tiers():
    diag = jobs_for('poly_diag', scale='tiny')
    assert len(diag) == 1 and diag[0]['env']['OPERATOR'] == 'polynomial'
    main = jobs_for('poly', datasets=list(DATASET_ITEMS), scale='tiny')
    assert len(main) == 3 * 2 * 2  # datasets x shared methods x seeds
    assert {j['method'] for j in main} == {'vanilla', 'si_sd_replay'}
    assert all('POLY_MODE' not in j['env'] for j in main)
    rel = jobs_for('poly_rel', datasets=list(DATASET_ITEMS), scale='tiny')
    assert len(rel) == 6 and all(j['env']['POLY_MODE'] == 'relative' for j in rel)
    assert all('_rel/' in j['key'] for j in rel)


def test_poly_runs_pair_with_the_additive_base():
    base = {(j['dataset'], j['method'], j['seed']): j['key']
            for j in jobs_for('base', datasets=list(DATASET_ITEMS), scale='tiny')}
    for j in jobs_for('poly', datasets=list(DATASET_ITEMS), scale='tiny'):
        assert j['key'].replace('/polynomial/', '/additive/') == base[(j['dataset'], j['method'],
                                                                        j['seed'])]


def test_poly_report_on_a_fake_adapter(tmp_path):
    pytest.importorskip('safetensors')
    from safetensors.torch import save_file
    from scripts.poly_report import main
    run = tmp_path / 'run'
    adapter = run / 'checkpoints' / 'seed_41' / 'after_task_0'
    adapter.mkdir(parents=True)
    (run / 'manifest.json').write_text(json.dumps({'operator': 'polynomial', 'poly_lambda': 0.25,
                                                   'poly_mode': 'fixed'}))
    (adapter / 'adapter_config.json').write_text(json.dumps({'r': 4, 'lora_alpha': 8}))
    g = torch.Generator().manual_seed(0)
    state = {}
    for name in ('q_proj', 'v_proj'):
        prefix = f'base_model.model.model.layers.0.self_attn.{name}'
        state[f'{prefix}.lora_A.weight'] = torch.randn(4, 16, generator=g)
        state[f'{prefix}.lora_B.weight'] = torch.randn(12, 4, generator=g) * 1e-3
    save_file(state, str(adapter / 'adapter_model.safetensors'))
    [rep] = main([str(run), '--rank-tol', '1e-2', '--json', str(tmp_path / 'r.json')])
    assert rep['modules'] == 2 and rep['nominal_rank'] == 14
    assert rep['square_over_linear']['max'] < 1e-2  # small B: the square term is negligible
    assert rep['realized_rank']['max'] <= 4  # its extra directions fall below the tolerance
    [rel] = main([str(run), '--mode', 'relative', '--no-rank'])
    assert rel['square_over_linear']['median'] == pytest.approx(0.25)


def test_methods_filter_splits_a_tier():
    vanilla = jobs_for('poly', datasets=list(DATASET_ITEMS), scale='tiny', methods=['vanilla'])
    assert len(vanilla) == 6 and {j['method'] for j in vanilla} == {'vanilla'}


def test_hoffman2_platform_uses_its_own_template_and_full_a100_speed():
    [job] = jobs_for('poly_diag', scale='tiny', platform='hoffman2')
    assert job['template'] == 'slurm/run_hoffman2.sbatch'
    assert job['hours_here'] == job['est'] and job['fits']
