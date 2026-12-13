"""Re-export the model-agnostic fused-MoE kernels from woct0rdho's repo.

The kernels live in the `qwen3_moe_fused` package of `transformers-qwen3-moe-fused`
(Apache-2.0; fork `potto007/transformers-qwen3-moe-fused`). Resolution order:

1. `QWEN3_MOE_FUSED_REPO`: a checkout of that repo, put first on `sys.path`.
2. An installed `qwen3_moe_fused` (editable, or the `fused-moe` extra).
3. Neither: ImportError naming both options.
"""

import importlib.util
import os
import sys

REPO_ENV = "QWEN3_MOE_FUSED_REPO"
PACKAGE = "qwen3_moe_fused"


def resolve_kernel_source() -> str:
    repo = os.environ.get(REPO_ENV)
    if repo:
        if not os.path.isfile(os.path.join(repo, PACKAGE, "__init__.py")):
            raise ImportError(
                f"{REPO_ENV}={repo!r} has no {PACKAGE}/ package; point it at a "
                "transformers-qwen3-moe-fused checkout"
            )
        if PACKAGE in sys.modules:
            loaded = getattr(sys.modules[PACKAGE], "__file__", None)
            if not loaded or os.path.realpath(
                os.path.dirname(os.path.dirname(loaded))
            ) != os.path.realpath(repo):
                raise ImportError(
                    f"{PACKAGE} is already imported from {loaded or 'a namespace'}, "
                    f"not {REPO_ENV}={repo!r}"
                )
        while repo in sys.path:
            sys.path.remove(repo)
        sys.path.insert(0, repo)
        return repo
    spec = importlib.util.find_spec(PACKAGE)
    if spec is None or spec.origin is None:
        raise ImportError(
            f"fused-MoE kernels not found: install {PACKAGE} into a venv that "
            "already has torch, triton, transformers, bitsandbytes and accelerate "
            "(`uv sync --inexact --extra fused-moe`, or `uv pip install -e "
            "<checkout>`) or set "
            f"{REPO_ENV} to a transformers-qwen3-moe-fused checkout"
        )
    return os.path.dirname(os.path.dirname(spec.origin))


KERNEL_SOURCE = resolve_kernel_source()

# --- transformers 5.5 compatibility shims for the v4-targeted upstream repo ---
# OutputRecorder moved from transformers.utils.generic to
# transformers.utils.output_capturing.
import transformers.utils.generic as _tf_generic  # noqa: E402

if not hasattr(_tf_generic, "OutputRecorder"):
    from transformers.utils.output_capturing import OutputRecorder as _OutputRecorder  # noqa: E402

    _tf_generic.OutputRecorder = _OutputRecorder

# These are model-agnostic: a 3D-weight grouped-GEMM linear, its 4-bit variant, and the
# token-by-expert sorting helper. Same code verified correct on the 5090 (sm_120).
from qwen3_moe_fused.kernels.indexing import get_expert_offsets_and_idx  # noqa: E402
from qwen3_moe_fused.modular_qwen3_moe_fused import MoeFusedLinear  # noqa: E402
from qwen3_moe_fused.quantize.layer import MoeFusedLinear4bit  # noqa: E402

__all__ = [
    "MoeFusedLinear",
    "MoeFusedLinear4bit",
    "get_expert_offsets_and_idx",
    "KERNEL_SOURCE",
]
