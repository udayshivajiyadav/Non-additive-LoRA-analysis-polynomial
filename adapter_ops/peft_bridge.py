"""Experimental PEFT bridge for the official ComposeCL code.

Intended for PEFT 0.19.1, native torch.nn.Linear Qwen3 projections, BF16.
Installed at interpreter startup by hooks/sitecustomize.py.  This preserves
upstream train.py/evaluate.py and thus the paper's anchor/merge logic.

Non-standard operators have not been GPU-validated in the published pipeline.
The bridge is deliberately version-guarded and refuses unsupported merges.
"""
from __future__ import annotations
import json
import os
from types import MethodType

from .operators import (
    adapter_delta, orthogonal_delta, orthogonal_forward, polynomial_forward,
    moment_forward, sparse_forward, update_route_bias, MomentTracker, MOMENT_DEFAULTS, POLY_MODES, SUPPORTED,
)


def moment_config_from_env() -> dict:
    """Moment-gate settings from COMPOSE_MOMENT_* (defaults: the project spec)."""
    return {
        "beta": float(os.environ.get("COMPOSE_MOMENT_BETA", MOMENT_DEFAULTS["beta"])),
        "penalty": float(os.environ.get("COMPOSE_MOMENT_PENALTY", MOMENT_DEFAULTS["penalty"])),
        "floor": float(os.environ.get("COMPOSE_MOMENT_FLOOR", MOMENT_DEFAULTS["floor"])),
        "normalize": os.environ.get("COMPOSE_MOMENT_NORMALIZE", "0") == "1",
    }


def install():
    op = os.environ.get("COMPOSE_LORA_OPERATOR", "additive").lower()
    if op not in SUPPORTED:
        raise RuntimeError(f"Unknown COMPOSE_LORA_OPERATOR={op!r}")
    if op == "additive":
        return
    import torch
    from torch.nn import functional as F
    import peft
    from peft.tuners.lora.layer import Linear as PeftLoraLinear

    if getattr(peft, "__version__", "") != "0.19.1":
        raise RuntimeError("PEFT 0.19.1 required by experimental bridge; found "
                           + str(getattr(peft, "__version__", "unknown")))
    if getattr(PeftLoraLinear, "_compose_op_patched", False):
        return

    original_forward = PeftLoraLinear.forward
    original_delta = PeftLoraLinear.get_delta_weight
    original_get_peft_model = peft.get_peft_model
    polynomial_lambda = float(os.environ.get("COMPOSE_POLY_LAMBDA", "0.25"))
    polynomial_mode = os.environ.get("COMPOSE_POLY_MODE", "fixed")
    if polynomial_mode not in POLY_MODES:
        raise RuntimeError(f"COMPOSE_POLY_MODE must be one of {POLY_MODES}")
    group_size = int(os.environ.get("COMPOSE_GROUP_SIZE", "2"))
    top_k = int(os.environ.get("COMPOSE_TOP_K", "1"))
    route_balance = float(os.environ.get("COMPOSE_ROUTE_BALANCE", "0"))
    if route_balance and op != "sparse":
        raise RuntimeError("COMPOSE_ROUTE_BALANCE applies to the sparse operator only")
    if not 0.0 <= route_balance <= 0.1:
        raise RuntimeError("COMPOSE_ROUTE_BALANCE must be in [0, 0.1]")
    moment_cfg = moment_config_from_env()
    if op == "moment":
        MomentTracker(1, **moment_cfg)  # fail at startup, not mid-run, on bad settings
    stats_dir = os.environ.get("COMPOSE_STATS_DIR")  # where gate_stats.jsonl goes (runner sets it)

    from torch.utils.checkpoint import checkpoint

    def recompute(fn, *tensors):
        """Run a branch that builds a weight-sized temporary without keeping it.

        Under grad the branch is recomputed in the backward pass, so only its
        small inputs are stored (a 20 GB GPU cannot hold 252 dense updates).
        """
        if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
            return checkpoint(fn, *tensors, use_reentrant=False)
        return fn(*tensors)

    # Sparse routing diagnostics: how often each rank group is picked, per
    # module, over training forwards of the student adapter. Written next to
    # each task's checkpoint (route_stats.json) and reset, so drift/collapse
    # across tasks is visible. Padding tokens are counted (the layer cannot see
    # the attention mask). Disable with COMPOSE_ROUTE_STATS=0.
    route_stats = op == "sparse" and os.environ.get("COMPOSE_ROUTE_STATS", "1") != "0"
    route_registry = {}

    def record_routes(name, mask):
        flat = mask.reshape(-1, mask.shape[-1])
        entry = route_registry.get(name)
        if entry is None:
            entry = route_registry[name] = {
                "counts": torch.zeros(flat.shape[-1], device=flat.device),
                "tokens": 0,
            }
        entry["counts"] += flat.sum(0)
        entry["tokens"] += flat.shape[0]

    def flush_route_stats(directory):
        if not route_registry:
            return
        modules = {name: {"counts": entry["counts"].tolist(), "tokens": entry["tokens"]}
                   for name, entry in route_registry.items()}
        route_registry.clear()
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "route_stats.json"), "w") as handle:
            json.dump({"group_size": group_size, "top_k": top_k, "modules": modules}, handle)

    # Moment-gate diagnostics: the gates each module had when its adapter was
    # merged into the base (the gates baked into that task's merged weights),
    # plus the EMA statistics and the number of tracker updates (which should
    # equal the task's optimizer steps). One JSON line per merge, i.e. per task,
    # appended to $COMPOSE_STATS_DIR/gate_stats.jsonl. Summarize with
    # scripts/gate_report.py.
    gate_registry = {}

    def record_gates(layer, adapter, tracker):
        name = getattr(layer, "_compose_name", None) or f"?{id(layer)}"
        if adapter != "default":
            name += f"[{adapter}]"
        gate_registry[name] = tracker.summary()

    def flush_gate_stats():
        if not gate_registry:
            return
        modules = dict(gate_registry)
        gate_registry.clear()
        if not stats_dir:
            return
        os.makedirs(stats_dir, exist_ok=True)
        path = os.path.join(stats_dir, "gate_stats.jsonl")
        index = 0
        if os.path.exists(path):  # count earlier merges, so a resumed run keeps numbering
            with open(path) as handle:
                index = sum(1 for line in handle if line.strip())
        record = {"merge_index": index, **moment_cfg, "modules": modules}
        with open(path, "a") as handle:
            handle.write(json.dumps(record) + "\n")

    # Load-balancing state of the sparse router: one non-trainable bias per group, per adapter.
    # It sits in a module dict whose name starts with "lora_", so that PEFT saves it with the
    # adapter (the evaluation process reloads checkpoints) and upstream's SelfDistillation copies it
    # into the frozen teacher adapter by parameter name (".default." -> ".<teacher>."); the nested
    # module gives it the "lora_route.<adapter>.bias" path both of those rely on. It is created in
    # update_layer, which PEFT calls for every adapter it builds, the student and each teacher.
    original_update_layer = PeftLoraLinear.update_layer

    def update_layer(self, adapter_name, r, *args, **kwargs):
        out = original_update_layer(self, adapter_name, r, *args, **kwargs)
        if op == "sparse" and route_balance and r:
            if not hasattr(self, "lora_route"):
                self.lora_route = torch.nn.ModuleDict()
            if adapter_name not in self.lora_route:
                holder = torch.nn.Module()
                holder.bias = torch.nn.Parameter(
                    torch.zeros(r // group_size, dtype=torch.float32,
                                device=self.lora_A[adapter_name].weight.device), requires_grad=False)
                self.lora_route[adapter_name] = holder
        return out

    original_delete_adapter = PeftLoraLinear.delete_adapter

    def delete_adapter(self, adapter_name):
        """Drop the route bias with its adapter: upstream deletes the teacher before it saves the task's
        checkpoint, and a leftover teacher bias would be written into that checkpoint."""
        out = original_delete_adapter(self, adapter_name)
        route = getattr(self, "lora_route", None)
        if route is not None and adapter_name in route:
            del route[adapter_name]
        return out

    def attach_extras(model):
        if op != "orthogonal":
            return model
        for layer in model.modules():
            if not isinstance(layer, PeftLoraLinear):
                continue
            if not isinstance(layer.get_base_layer(), torch.nn.Linear):
                raise RuntimeError("orthogonal bridge supports nn.Linear only")
            # The A factor forms a low-rank skew generator. B is unused.
            for adapter in layer.lora_A:
                layer.lora_B[adapter].weight.requires_grad_(False)
                name = "compose_skew_" + adapter
                if not hasattr(layer, name):
                    a = layer.lora_A[adapter].weight
                    layer.register_parameter(name, torch.nn.Parameter(
                        torch.zeros(a.shape[0], a.shape[0], device=a.device,
                                    dtype=a.dtype)))
        return model

    def get_delta_weight(self, adapter):
        if not isinstance(self.get_base_layer(), torch.nn.Linear):
            raise RuntimeError("custom bridge supports nn.Linear only")
        if adapter not in self.lora_A:
            return original_delta(self, adapter)
        A = self.lora_A[adapter].weight
        B = self.lora_B[adapter].weight
        W = self.get_base_layer().weight
        scale = self.scaling[adapter]
        if op == "orthogonal":
            P = getattr(self, "compose_skew_" + adapter)
            return orthogonal_delta(W, A, P)
        if op == "sparse":
            raise RuntimeError("Input-dependent sparse operator cannot be merged into static weights")
        if op == "moment":
            tracker = getattr(self, "_compose_tracker_"+adapter, None)
            if tracker is None:  # never ran a forward: gates are 1 (additive)
                gate = torch.ones(A.shape[0], device=A.device, dtype=A.dtype)
            else:
                gate = tracker.gates().to(device=A.device, dtype=A.dtype)
                record_gates(self, adapter, tracker)
            return adapter_delta(W,A,B,scale,op,moment_gate=gate)
        return adapter_delta(W,A,B,scale,op,polynomial_lambda=polynomial_lambda,
                             polynomial_mode=polynomial_mode)

    def custom_forward(self, x, *args, **kwargs):
        if self.disable_adapters or self.merged:
            return original_forward(self, x, *args, **kwargs)
        if not isinstance(self.get_base_layer(), torch.nn.Linear):
            raise RuntimeError("custom bridge supports nn.Linear only")
        result = self.base_layer(x, *args, **kwargs)
        torch_result_dtype = result.dtype  # PEFT adds in promoted precision, casts once at the end
        for adapter in self.active_adapters:
            if adapter not in self.lora_A:
                continue
            A = self.lora_A[adapter].weight
            B = self.lora_B[adapter].weight
            x_drop = self.lora_dropout[adapter](x.to(A.dtype))  # cast, then dropout, as PEFT does
            scale = self.scaling[adapter]
            if op == "sparse":
                z = F.linear(x_drop, A)
                bias = None
                if route_balance:
                    route = getattr(self, "lora_route", None)
                    if route is None or adapter not in route:
                        raise RuntimeError(
                            f"route balancing is on but adapter {adapter!r} has no route bias "
                            "(a checkpoint saved without balancing, or loaded before the bridge?)")
                    bias = route[adapter].bias
                residual, mask = sparse_forward(z, B, group_size=group_size,
                                                top_k=top_k, scale=scale, route_bias=bias)
                # Only the student, only while training. Upstream does not use gradient checkpointing,
                # so a layer's forward runs once per step; a recomputed forward would update twice.
                if bias is not None and self.training and adapter == "default":
                    update_route_bias(bias, mask, top_k=top_k, rate=route_balance)
                if route_stats and self.training and adapter == "default":
                    record_routes(getattr(self, "_compose_name", "?"), mask)
            elif op == "orthogonal":
                P = getattr(self, "compose_skew_" + adapter)
                W = self.get_base_layer().weight
                residual = recompute(lambda xi, Ai, Pi: orthogonal_forward(xi, W, Ai, Pi),
                                     x_drop, A, P)
            elif op == "moment":
                name = "_compose_tracker_" + adapter
                tracker = getattr(self, name, None)
                if tracker is None:
                    tracker = MomentTracker(A.shape[0], device=A.device, **moment_cfg)
                    setattr(self, name, tracker)
                # One update per optimizer step, not per forward: upstream's anchored
                # loop runs two student forwards per step (task batch and replay batch),
                # so counting forwards would give merge and si_sd_replay_merge different
                # gate time constants. The optimizer's in-place step bumps the factors'
                # version counters, so an unchanged (A, B) pair is never sampled twice.
                # Frozen adapters (the distillation/replay teachers) never update.
                if self.training and A.requires_grad:
                    key = (A._version, B._version)
                    if key != tracker.last_key:
                        tracker.update(A, B)
                        tracker.last_key = key
                residual = moment_forward(x_drop, A, B, tracker.gates().to(A.dtype), scale)
            elif op == "polynomial":
                residual = polynomial_forward(x_drop, A, B, scale, polynomial_lambda,
                                              polynomial_mode)
            else:  # hadamard, norm_preserving: dense update, recomputed in backward
                W = self.get_base_layer().weight
                residual = recompute(
                    lambda xi, Ai, Bi: F.linear(
                        xi, adapter_delta(W.to(Ai.dtype), Ai, Bi, scale, op)),
                    x_drop, A, B)
            result = result + residual
        return result.to(torch_result_dtype)

    def patched_get_peft_model(*args, **kwargs):
        model = attach_extras(original_get_peft_model(*args, **kwargs))
        if route_stats or op == "moment":
            for module_name, module in model.named_modules():
                if isinstance(module, PeftLoraLinear):
                    module._compose_name = module_name
        return model

    original_save = peft.PeftModel.save_pretrained

    def save_pretrained_with_routes(self, save_directory, *args, **kwargs):
        result = original_save(self, save_directory, *args, **kwargs)
        if route_stats:
            flush_route_stats(str(save_directory))
        return result

    # Upstream merges with model.merge_and_unload(), which PeftModel forwards to
    # LoraModel; every layer's get_delta_weight runs inside it (recording gates),
    # and the stats are written once all layers are merged.
    from peft.tuners.lora import LoraModel
    original_merge_and_unload = LoraModel.merge_and_unload

    def merge_and_unload_with_gates(self, *args, **kwargs):
        gate_registry.clear()
        result = original_merge_and_unload(self, *args, **kwargs)
        flush_gate_stats()
        return result

    PeftLoraLinear.forward = custom_forward
    PeftLoraLinear.update_layer = update_layer
    PeftLoraLinear.delete_adapter = delete_adapter
    PeftLoraLinear.get_delta_weight = get_delta_weight
    PeftLoraLinear._compose_op_patched = True
    peft.get_peft_model = patched_get_peft_model
    peft.PeftModel.save_pretrained = save_pretrained_with_routes
    if op == "moment":
        LoraModel.merge_and_unload = merge_and_unload_with_gates
    print(f"[compose-cl-extension] Installed experimental PEFT operator: {op}", flush=True)
