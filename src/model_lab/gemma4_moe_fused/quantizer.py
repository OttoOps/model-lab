"""Teach transformers 5.5's Bnb4BitHfQuantizer to 4-bit-quantize the fused MoE experts.

transformers 5 refactored the load-time quantization path. Two facts make the adaptation
small:

  * `param_needs_quantization(model, param_name)` drives BOTH the per-param quantize op
    (`Bnb4bitQuantize`, which is generic over any module whose target param is a
    Params4bit) AND `param_element_size` (returns 0.5 bytes for quantized params -> the
    device-map planner counts the experts as nf4 ~8.5GB instead of bf16 ~34GB, so they
    no longer spill to CPU/disk).
  * `_process_model_before_weight_loading` calls the stock `replace_with_bnb_linear`
    (nn.Linear -> Linear4bit); MoeFusedLinear is not an nn.Linear, so it is left for us.

So we only override those two methods. The quantize op itself needs no change.
See docs/blog/moe-4bit-port.md.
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
    # Stock path first: nn.Linear (attention + dense MLP) -> Linear4bit, sets
    # modules_to_not_convert.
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
