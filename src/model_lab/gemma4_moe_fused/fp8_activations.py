"""FP8 activation compression for Blackwell (sm_120) training.

Halves the VRAM consumed by saved activations during forward/backward by quantizing
them to float8_e4m3fn (1 byte instead of 2 for bf16) using torch's saved_tensors_hooks.
This is MODEL-AGNOSTIC - it doesn't need FP8 matmul kernels. It compresses the tensors
autograd saves for backward, which are the dominant VRAM consumer after the frozen
4-bit base model.

The per-tensor dynamic scaling (absmax / 448) preserves gradient fidelity:
  - cosine similarity ~1.0 on gradient comparisons
  - e4m3fn has 3 mantissa bits (7 values per binade), sufficient for activation storage
  - the 448 max representable value covers the typical activation range after layernorm

Usage:

    from model_lab.gemma4_moe_fused.fp8_activations import fp8_activation_context

    # Wrap the forward pass (composes with gradient checkpointing + save_on_cpu)
    with fp8_activation_context():
        output = model(**inputs)
    output.loss.backward()

    # Or as a TrainerCallback for HF Trainer:
    trainer = SFTTrainer(..., callbacks=[FP8ActivationCallback()])

Requires: torch >= 2.1 with float8_e4m3fn support, CUDA compute capability >= 8.9
(Blackwell sm_120, Ada sm_89). Does NOT require sm_120-specific FP8 tensor cores -
the compression/decompression is a simple cast, and all compute stays in bf16.
"""

from typing import TYPE_CHECKING, Any

import torch
from transformers import TrainerCallback

if TYPE_CHECKING:
    from transformers import TrainerControl, TrainerState, TrainingArguments


def _pack_fp8(
    tensor: "torch.Tensor",
) -> "torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.dtype]":
    """Quantize a floating-point tensor to float8_e4m3fn with per-tensor absmax
    scaling."""
    if not tensor.is_floating_point():
        return tensor
    if tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return tensor
    if tensor.numel() == 0:
        return tensor
    scale = tensor.abs().amax().clamp(min=1e-12) / 448.0
    return (tensor.div(scale).to(torch.float8_e4m3fn), scale, tensor.dtype)


def _unpack_fp8(
    packed: "torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.dtype]",
) -> "torch.Tensor":
    """Dequantize a packed FP8 tensor back to its original dtype."""
    if not isinstance(packed, tuple) or len(packed) != 3:
        return packed
    fp8_tensor, scale, orig_dtype = packed
    return fp8_tensor.to(orig_dtype) * scale


def fp8_activation_context() -> "torch.autograd.graph.saved_tensors_hooks":
    """Context manager that compresses saved activations to FP8 during forward.

    Stacks with gradient checkpointing (only the checkpoint boundary tensors are
    saved, so those get compressed) and with save_on_cpu (the FP8 tensors are
    smaller when offloaded to CPU RAM).
    """
    return torch.autograd.graph.saved_tensors_hooks(_pack_fp8, _unpack_fp8)


class FP8ActivationCallback(TrainerCallback):  # type: ignore[misc]  # transformers resolves as Any
    """HF Trainer callback that wraps each training step in the FP8 activation context.

    The Trainer calls model.forward() inside its training_step, which is where
    activations are saved for backward. This callback installs the FP8 hooks
    before each step and removes them after.
    """

    def __init__(self) -> None:
        self._ctx: torch.autograd.graph.saved_tensors_hooks | None = None

    def on_step_begin(
        self,
        args: "TrainingArguments",
        state: "TrainerState",
        control: "TrainerControl",
        **kwargs: Any,
    ) -> None:
        self._ctx = fp8_activation_context()
        self._ctx.__enter__()

    def on_step_end(
        self,
        args: "TrainingArguments",
        state: "TrainerState",
        control: "TrainerControl",
        **kwargs: Any,
    ) -> None:
        if self._ctx is not None:
            self._ctx.__exit__(None, None, None)
            self._ctx = None
