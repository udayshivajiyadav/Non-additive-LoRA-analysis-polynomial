#!/usr/bin/env python3
"""How big the polynomial square term is in a trained adapter, and the update's realized rank.

    python scripts/poly_report.py runs/symbol_qa/vanilla/polynomial/r8_all_qwen3-1.7b-base_T5_n6/seed_41
    python scripts/poly_report.py <run_dir> --no-rank            # norms only (fast)
    python scripts/poly_report.py <adapter_dir> --operator additive  # realized rank of any dense adapter

Finds every saved PEFT adapter (adapter_config.json + adapter_model.safetensors or .bin) under
the path, e.g. one per task checkpoint, and reports per adapter:

* square/linear: ||c M*M||_F / ||M||_F per module, with M = rho B A and c the coefficient the
  operator uses (lambda for the spec's fixed mode; for relative mode it is lambda by
  construction). Computed exactly from r x r and r(r+1)/2 x r(r+1)/2 Gram matrices, no dense
  update. Near zero means the polynomial run trained as additive LoRA.
* realized rank: singular values of the module's dense update (M + c M*M for polynomial,
  M for additive); counted above --rank-tol times the largest, plus the entropy effective
  rank. The nominal ceiling is r for additive and r(r+3)/2 (44 at r = 8) for polynomial.

The lambda and mode come from the run's manifest.json when there is one; flags override.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from adapter_ops.operators import (low_rank_fro_norm, polynomial_factors,  # noqa: E402
                                   polynomial_square_coef)


def load_state(adapter_dir: Path) -> dict[str, torch.Tensor]:
    st = adapter_dir / 'adapter_model.safetensors'
    if st.is_file():
        from safetensors.torch import load_file
        return load_file(str(st))
    return torch.load(adapter_dir / 'adapter_model.bin', map_location='cpu', weights_only=True)


def lora_pairs(state: dict[str, torch.Tensor]):
    """{module: (A, B)} for the default adapter's lora_A / lora_B weights."""
    pairs = {}
    for key, value in state.items():
        if '.lora_A.' in key:
            module = key.split('.lora_A.')[0]
            b_key = key.replace('.lora_A.', '.lora_B.')
            if b_key in state:
                pairs[module] = (value.float(), state[b_key].float())
    return dict(sorted(pairs.items()))


def find_manifest(path: Path) -> dict:
    for parent in [path, *path.parents]:
        manifest = parent / 'manifest.json'
        if manifest.is_file():
            return json.loads(manifest.read_text())
    return {}


def realized_rank(delta: torch.Tensor, tol: float) -> tuple[int, float]:
    s = torch.linalg.svdvals(delta.double())
    if s.numel() == 0 or s[0] <= 0:
        return 0, 0.0
    p = (s / s.sum()).clamp_min(1e-300)
    return int((s > tol * s[0]).sum()), float(torch.exp(-(p * p.log()).sum()))


def module_report(A, B, scale, lam, mode, operator, do_rank, tol):
    row = {}
    n_m = float(low_rank_fro_norm(A, B)) * scale
    row['norm_M'] = n_m
    if operator == 'polynomial':
        c = polynomial_square_coef(A, B, scale, lam, mode)
        A2, B2 = polynomial_factors(A, B)
        n_sq = float(c) * float(low_rank_fro_norm(A2, B2))
        row['square_over_linear'] = n_sq / n_m if n_m > 0 else 0.0
    if do_rank:
        delta = scale * (B @ A)
        if operator == 'polynomial':
            A2, B2 = polynomial_factors(A, B)
            delta = delta + float(polynomial_square_coef(A, B, scale, lam, mode)) * (B2 @ A2)
        row['rank'], row['eff_rank'] = realized_rank(delta, tol)
    return row


def summarize(rows: dict, key: str):
    vals = [r[key] for r in rows.values() if key in r]
    if not vals:
        return None
    return {'median': statistics.median(vals), 'max': max(vals), 'min': min(vals)}


def report(adapter_dir: Path, args) -> dict:
    cfg = json.loads((adapter_dir / 'adapter_config.json').read_text())
    manifest = find_manifest(adapter_dir)
    operator = args.operator or manifest.get('operator', 'polynomial')
    lam = args.lam if args.lam is not None else manifest.get('poly_lambda', 0.25)
    mode = args.mode or manifest.get('poly_mode', 'fixed')
    r, alpha = cfg['r'], cfg['lora_alpha']
    scale = alpha / math.sqrt(r) if cfg.get('use_rslora') else alpha / r
    pairs = lora_pairs(load_state(adapter_dir))
    rows = {m: module_report(A, B, scale, lam, mode, operator, not args.no_rank, args.rank_tol)
            for m, (A, B) in pairs.items()}
    nominal = r * (r + 3) // 2 if operator == 'polynomial' else r
    return {'adapter': str(adapter_dir), 'operator': operator, 'rank': r, 'alpha': alpha,
            'poly_lambda': lam, 'poly_mode': mode, 'modules': len(rows),
            'nominal_rank': nominal,
            'square_over_linear': summarize(rows, 'square_over_linear'),
            'realized_rank': summarize(rows, 'rank'),
            'effective_rank': summarize(rows, 'eff_rank'),
            **({'per_module': rows} if args.per_module else {})}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('path', type=Path, help='a run directory or one adapter directory')
    p.add_argument('--operator', choices=['polynomial', 'additive'], default=None,
                   help='default: from manifest.json, else polynomial')
    p.add_argument('--lam', type=float, default=None, help='default: from manifest.json, else 0.25')
    p.add_argument('--mode', choices=['fixed', 'relative'], default=None)
    p.add_argument('--no-rank', action='store_true', help='skip the SVDs (norms only)')
    p.add_argument('--rank-tol', type=float, default=1e-3,
                   help='singular values above this fraction of the largest count toward rank')
    p.add_argument('--per-module', action='store_true', help='include every module in --json')
    p.add_argument('--json', type=Path, default=None, help='also write the report here')
    args = p.parse_args(argv)

    dirs = sorted({c.parent for c in args.path.rglob('adapter_config.json')})
    if (args.path / 'adapter_config.json').is_file():
        dirs = [args.path]
    if not dirs:
        raise SystemExit(f'no adapter_config.json under {args.path}')
    reports = [report(d, args) for d in dirs]
    for rep in reports:
        line = f"{rep['adapter']}: {rep['modules']} modules, {rep['operator']}"
        if rep['operator'] == 'polynomial':
            line += f" (lambda {rep['poly_lambda']:g}, {rep['poly_mode']})"
            sq = rep['square_over_linear']
            line += f"\n  square/linear norm: median {sq['median']:.3g}, max {sq['max']:.3g}"
        if rep['realized_rank']:
            rr, er = rep['realized_rank'], rep['effective_rank']
            line += (f"\n  realized rank (nominal {rep['nominal_rank']}): median {rr['median']:g}, "
                     f"range {rr['min']}-{rr['max']}; entropy effective rank median "
                     f"{er['median']:.2f}")
        print(line)
    if args.json:
        args.json.write_text(json.dumps(reports, indent=2) + '\n')
    return reports


if __name__ == '__main__':
    main()
