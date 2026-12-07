"""Pure PyTorch algebra for LoRA update operators.

All variants operate on a frozen base W (out,in), A (rank,in), B (out,rank).
The returned effective delta is added to W.  Functions are intentionally kept
independent of PEFT to permit unit tests without transformer dependencies.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

SUPPORTED = (
    "additive", "hadamard", "polynomial", "orthogonal", "moment", "sparse", "norm_preserving"
)


POLY_MODES = ("fixed", "relative")


def adapter_delta(base: torch.Tensor, A: torch.Tensor, B: torch.Tensor,
                  scale: float, operator: str, *, polynomial_lambda: float = 0.25,
                  polynomial_mode: str = "fixed",
                  moment_gate: torch.Tensor | None = None) -> torch.Tensor:
    """Dense deltas for weight-space operators; do not use for sparse routing."""
    if operator not in SUPPORTED:
        raise ValueError(operator)
    raw = B @ A
    if operator == "additive":
        return scale * raw
    if operator == "hadamard":
        return scale * base * raw
    if operator == "polynomial":
        m = scale * raw
        sq = m.square()
        if polynomial_mode == "fixed":
            return m + polynomial_lambda * sq
        if polynomial_mode != "relative":
            raise ValueError(f"polynomial_mode must be one of {POLY_MODES}")
        # relative: the square term is rescaled to lambda times the linear term's Frobenius
        # norm. The ratio is a detached constant, as in polynomial_forward.
        with torch.no_grad():
            n_sq = sq.double().norm()
            ratio = (m.double().norm() / n_sq) if n_sq > 0 else n_sq.new_zeros(())
        return m + (polynomial_lambda * ratio).to(m.dtype) * sq
    if operator == "moment":
        if moment_gate is None or moment_gate.shape != (A.shape[0],):
            raise ValueError("moment requires rank-wise gate")
        return scale * ((B * moment_gate.unsqueeze(0)) @ A)
    if operator == "norm_preserving":
        m = scale * raw
        w_new = base + m
        norm_before = base.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
        norm_after = w_new.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
        return (w_new.float() * (norm_before / norm_after) - base.float()).to(base.dtype)
    raise ValueError(f"{operator}: needs orthogonal_delta or sparse_forward")


def orthogonal_low_rank_core(A: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """Return D s.t. Q=I+A.T @ D @ A is an orthogonal Cayley transform.

    S=A.T@(P-P.T)@A, Q=(I-S)(I+S)^-1.
    Q-I=-2 A.T [I+(P-P.T) A A.T]^-1 (P-P.T) A.
    Uses an r x r solve, not an n x n inverse. Float32 for stability.
    """
    a = A.float()
    p = P.float()
    k = p - p.T
    eye = torch.eye(k.shape[0], device=k.device, dtype=k.dtype)
    return -2.0 * torch.linalg.solve(eye + k @ (a @ a.T), k)


def orthogonal_delta(base: torch.Tensor, A: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    a = A.float()
    d = orthogonal_low_rank_core(a, P)
    return (((base.float() @ a.T) @ d) @ a).to(base.dtype)


def sparse_forward(z: torch.Tensor, B: torch.Tensor, *, group_size: int,
                   top_k: int, scale: float,
                   route_bias: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Route rank groups by activation magnitude, independently for every token.

    z = input @ A.T, shape (batch,time,rank) or (batch,rank).
    Returns the adapter contribution and a binary mask of shape (..., n_groups),
    one row per token.  A token's routing depends only on its own activation,
    so it is causal, ignores padding, and is identical in teacher-forced
    training, prefill, and KV-cached one-token decoding.  (Averaging scores
    over the sequence would leak future/answer tokens at train time and cannot
    be reproduced when decoding.)  The router is an inexpensive *heuristic*
    baseline, not a learned reward router.

    ``route_bias`` (n_groups,) is the optional load-balancing state (see ``update_route_bias``).
    With a bias, groups are picked on their *share* of the token's activation energy plus the
    bias, so the bias means the same thing for every token and module; without one the pick is
    on the raw scores, exactly as before. The bias only decides *which* groups run: the gate is
    still the hard 0/1 mask, so it never rescales the output.
    """
    if z.ndim not in (2, 3):
        raise ValueError("expected 2D or 3D activation")
    rank = z.shape[-1]
    if rank % group_size:
        raise ValueError("rank must be divisible by group_size")
    n = rank // group_size
    if not 1 <= top_k <= n:
        raise ValueError("top_k out of range")
    # Score in float32 so near-ties are not decided by bf16 rounding.
    grouped = z.detach().float().reshape(*z.shape[:-1], n, group_size)
    scores = grouped.square().sum(-1)  # (..., n_groups), per token
    if route_bias is not None:
        scores = (scores / scores.sum(-1, keepdim=True).clamp_min(torch.finfo(scores.dtype).tiny)
                  + route_bias.to(device=scores.device, dtype=scores.dtype))
    chosen = scores.topk(top_k, dim=-1).indices
    mask = torch.zeros_like(scores).scatter_(-1, chosen, 1.0)
    rank_mask = mask.repeat_interleave(group_size, dim=-1).to(z.dtype)
    # F.linear (not matmul) so the GEMM is the one PEFT's own LoRA forward uses; with
    # every group active this is then bit-identical to the additive baseline.
    return F.linear(z * rank_mask, B) * scale, mask


def update_route_bias(route_bias: torch.Tensor, mask: torch.Tensor, *, top_k: int, rate: float) -> None:
    """Load balancing without a loss term (the bias update of DeepSeek-V3's auxiliary-loss-free router).

    After a training forward, every group used by fewer tokens than an even share (top_k / n_groups
    of them) has its bias raised by ``rate``, and every group used by more has it lowered, so
    over-used groups lose tokens to under-used ones. The bias takes no gradient and adds nothing to
    the training loss, so upstream's loop is untouched; it is saved with the adapter, because the
    evaluation process reloads checkpoints and must route the way training did.
    """
    with torch.no_grad():
        n = mask.shape[-1]
        usage = mask.reshape(-1, n).float().mean(0)           # share of tokens that picked each group
        route_bias.add_(rate * torch.sign(top_k / n - usage).to(route_bias.dtype))


MOMENT_DEFAULTS = {"beta": 0.95, "penalty": 0.5, "floor": 0.05, "normalize": False}


class MomentTracker:
    """Per-rank EMA of component strength and dispersion. Experimental heuristic.

    Component k's strength is s_k = ||A_k|| * ||B_k||. The gate is
    g_k = clamp(1 / (1 + penalty * std_k / mean_k), floor, 1), with mean and std
    from an EMA (``beta``) of s_k. The defaults are the project spec's formula.

    ``normalize`` (off by default, an ablation) rescales the gates to average 1,
    so they move weight between components instead of shrinking every one of
    them. With B growing from zero, every component looks volatile early in a
    task and the plain gates mostly act like a smaller learning rate; the
    normalized gates keep only the *relative* volatility. Normalized gates can
    exceed 1. When all components are equally volatile they are all exactly 1,
    i.e. additive LoRA.

    Keeps no optimizer state. It updates once whenever explicitly called; the
    training integration decides when (once per optimizer step).
    """
    def __init__(self, rank: int, *, beta: float = MOMENT_DEFAULTS["beta"],
                 penalty: float = MOMENT_DEFAULTS["penalty"],
                 floor: float = MOMENT_DEFAULTS["floor"],
                 normalize: bool = MOMENT_DEFAULTS["normalize"], device=None):
        if not 0.0 <= beta < 1.0:
            raise ValueError("beta must be in [0, 1)")
        if penalty < 0:
            raise ValueError("penalty must be non-negative")
        if not 0.0 < floor <= 1.0:
            raise ValueError("floor must be in (0, 1]")
        self.mean = torch.zeros(rank, device=device)
        self.var = torch.zeros(rank, device=device)
        self.beta = beta
        self.penalty = penalty
        self.floor = floor
        self.normalize = normalize
        self.count = 0
        self.last_key = None  # parameter versions at the last update (set by the bridge)

    @torch.no_grad()
    def update(self, A: torch.Tensor, B: torch.Tensor):
        s = A.float().norm(dim=1) * B.float().norm(dim=0)
        s = s.to(self.mean.device)
        if self.count == 0:
            self.mean.copy_(s)
            self.var.zero_()
        else:
            difference = s - self.mean
            self.mean.mul_(self.beta).add_(s * (1-self.beta))
            self.var.mul_(self.beta).add_((1-self.beta)*difference.square())
        self.count += 1

    def gates(self) -> torch.Tensor:
        rel = self.var.clamp_min(0).sqrt() / self.mean.abs().clamp_min(1e-6)
        g = (1 / (1+self.penalty * rel)).clamp(self.floor, 1.0)
        if self.normalize:
            g = g / g.mean()  # g >= floor > 0, so the mean is positive
        return g

    def summary(self) -> dict:
        """Plain-Python snapshot for logging (gates, EMA mean and std, update count)."""
        return {
            "gates": self.gates().tolist(),
            "strength_mean": self.mean.tolist(),
            "strength_std": self.var.clamp_min(0).sqrt().tolist(),
            "count": self.count,
        }


# --- Forward passes that never keep a weight-sized tensor for backward ----------
# adapter_delta() builds the dense (out, in) update. Applied per layer that stores
# a weight-sized tensor (fp32: ~14 GB across Qwen3-4B's 252 target matrices), far
# beyond a 20 GB GPU slice. The functions below give the same output (see tests).

def moment_forward(x: torch.Tensor, A: torch.Tensor, B: torch.Tensor,
                   gate: torch.Tensor, scale: float) -> torch.Tensor:
    """x -> scale * B diag(gate) A x, exactly, with no dense update."""
    return F.linear(F.linear(x, A) * gate, B) * scale


def polynomial_factors(A: torch.Tensor, B: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(A2, B2) with (B A) * (B A) (elementwise) = B2 @ A2, a rank-r(r+1)/2 product.

    M*M = sum over pairs i <= j of w_ij (b_i * b_j)(a_i * a_j)^T, with w = 1 on the
    diagonal and 2 off it; w is folded into B2.
    """
    r = A.shape[0]
    iu = torch.triu_indices(r, r, device=A.device)
    w = torch.where(iu[0] == iu[1], 1.0, 2.0).to(device=A.device, dtype=A.dtype)
    return A[iu[0]] * A[iu[1]], B[:, iu[0]] * B[:, iu[1]] * w


@torch.no_grad()
def low_rank_fro_norm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """||B @ A||_F without forming B @ A: sqrt(tr((B^T B)(A A^T))), in float64."""
    a, b = A.double(), B.double()
    return ((b.T @ b) * (a @ a.T)).sum().clamp_min(0).sqrt()


def polynomial_square_coef(A: torch.Tensor, B: torch.Tensor, scale: float, lam: float,
                           mode: str = "fixed") -> torch.Tensor | float:
    """Coefficient c with  lam-term = c * B2 @ A2  (see polynomial_factors).

    fixed:    lam * (scale B A)^2 elementwise, so c = lam * scale^2.
    relative: the square term is rescaled to lam * ||M||_F / ||M*M||_F times M*M, so its
              norm is lam times the linear term's. c = lam * scale * ||BA|| / ||B2 A2||,
              detached (a constant per step, no gradient through the ratio), and 0 while
              M = 0 (B starts at zero, so the first steps equal additive LoRA in both modes).
    """
    if mode == "fixed":
        return lam * scale * scale
    if mode != "relative":
        raise ValueError(f"polynomial mode must be one of {POLY_MODES}")
    A2, B2 = polynomial_factors(A.detach(), B.detach())
    n_sq = low_rank_fro_norm(A2, B2)
    if n_sq <= 0:
        return 0.0
    return float(lam * scale * low_rank_fro_norm(A, B) / n_sq)


def polynomial_forward(x: torch.Tensor, A: torch.Tensor, B: torch.Tensor,
                       scale: float, lam: float, mode: str = "fixed") -> torch.Tensor:
    """x -> (m + lam * m*m) x for m = scale * B A, exactly, in factored form.

    M*M (elementwise) is a rank-r(r+1)/2 LoRA (polynomial_factors), so no weight-sized
    tensor is built. ``mode="relative"`` rescales the square term (polynomial_square_coef).
    """
    A2, B2 = polynomial_factors(A, B)
    first = F.linear(F.linear(x, A), B) * scale
    second = F.linear(F.linear(x, A2), B2) * polynomial_square_coef(A, B, scale, lam, mode)
    return first + second


def orthogonal_forward(x: torch.Tensor, W: torch.Tensor, A: torch.Tensor,
                       P: torch.Tensor) -> torch.Tensor:
    """x -> x (W (Q - I))^T for the low-rank Cayley Q, without a dense update.

    Meant to run under activation recomputation: it casts W to A's dtype, and
    that copy is weight-sized, so it must not be kept for backward.
    """
    D = orthogonal_low_rank_core(A, P).to(A.dtype)
    WU = W.to(A.dtype) @ A.T
    return F.linear(F.linear(x, A) @ D.T, WU)
