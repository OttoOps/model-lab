"""Teach transformers' Bnb4BitHfQuantizer to 4-bit-quantize the fused MoE experts.

Verbatim port of src/model_lab/gemma4_moe_fused/quantizer.py (see its docstring for the
why); only the _kernels import source differs. Two overrides:

  * `param_needs_quantization` treats MoeFusedLinear4bit params as quantizable, which
    also makes `param_element_size` report 0.5 bytes so the device-map planner counts
    experts as nf4 (~17GB) instead of bf16 (~64GB) and keeps them on the GPU.
  * `_process_model_before_weight_loading` runs the stock nn.Linear walk, then swaps
    MoeFusedLinear -> MoeFusedLinear4bit (stock replace only handles nn.Linear).
"""

from typing import TYPE_CHECKING, Any

import bitsandbytes as bnb
from accelerate import init_empty_weights
from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer
from transformers.quantizers.quantizers_utils import get_module_from_name

from ._kernels import MoeFusedLinear, MoeFusedLinear4bit

if TYPE_CHECKING:
    from torch import nn
    from transformers import BitsAndBytesConfig, PreTrainedModel

_orig_process_before = Bnb4BitHfQuantizer._process_model_before_weight_loading


def _param_needs_quantization(
    self: "Bnb4BitHfQuantizer",
    model: "PreTrainedModel",
    param_name: str,
    **kwargs: Any,
) -> bool:
    module, name = get_module_from_name(model, param_name)
    return (
        isinstance(module, (bnb.nn.Linear4bit, MoeFusedLinear4bit)) and name != "bias"
    )


def _replace_moe_fused_with_4bit(
    model: "nn.Module",
    modules_to_not_convert: list[str],
    quantization_config: "BitsAndBytesConfig",
) -> None:
    """Recursively swap MoeFusedLinear -> MoeFusedLinear4bit (mirrors bnb's replace
    walk)."""
    for name, module in model.named_children():
        if (
            isinstance(module, MoeFusedLinear)
            and not isinstance(module, MoeFusedLinear4bit)
            and name not in modules_to_not_convert
        ):
            new_module = MoeFusedLinear4bit(
                module.in_features,
                module.out_features,
                module.num_experts,
                compute_dtype=quantization_config.bnb_4bit_compute_dtype,
                compress_statistics=quantization_config.bnb_4bit_use_double_quant,
                quant_type=quantization_config.bnb_4bit_quant_type,
                quant_storage=quantization_config.bnb_4bit_quant_storage,
            )
            # source_cls is read by Bnb4bitQuantize.convert (Conv1D transpose check);
            # set it.
            new_module.source_cls = MoeFusedLinear
            new_module.requires_grad_(False)
            model._modules[name] = new_module
        if len(list(module.children())) > 0:
            _replace_moe_fused_with_4bit(
                module, modules_to_not_convert, quantization_config
            )


def _process_model_before_weight_loading(
    self: "Bnb4BitHfQuantizer",
    model: "PreTrainedModel",
    device_map: object,
    **kwargs: Any,
) -> None:
    # Stock path first: nn.Linear (attention/DeltaNet/shared expert) -> Linear4bit.
    _orig_process_before(self, model, device_map, **kwargs)
    with init_empty_weights():
        _replace_moe_fused_with_4bit(
            model, self.modules_to_not_convert or [], self.quantization_config
        )


def patch_bnb_quantizer_v5() -> None:
    Bnb4BitHfQuantizer.param_needs_quantization = _param_needs_quantization
    Bnb4BitHfQuantizer._process_model_before_weight_loading = (
        _process_model_before_weight_loading
    )
