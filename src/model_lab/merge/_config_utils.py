"""Shared config.json hygiene for published artifacts.

Gemma-4's config is MoE-capable, so a dense (non-MoE) checkpoint carries the
expert-sizing fields as `null`: `num_experts`, `top_k_experts`,
`moe_intermediate_size`. When the text tower is extracted these get promoted to
the TOP level of config.json (model_type `gemma4_unified_text`), and the HF Hub
model-card parser then flags `"num_experts" must be a number` (its schema wants
a number, `null` fails). The dense flag `enable_moe_block: false` is a valid
bool and is intentionally LEFT in place - it documents the model is dense and is
the safest thing to keep for config loading.

`strip_null_moe_keys` removes only the null expert-sizing keys, at the top level
AND inside nested sub-configs (text_config/vision_config/audio_config), so it
cleans both the extracted-text/quant artifacts and the composite base alike.
"""

import json
from pathlib import Path
from typing import Any

# Expert-sizing keys that are `null` on a dense gemma-4 checkpoint. Stripped ONLY
# when their value is null; a real number is left untouched. `enable_moe_block`
# is deliberately not here (valid bool, kept to declare the model dense).
_NULLABLE_MOE_KEYS = ("num_experts", "top_k_experts", "moe_intermediate_size")
_SUBCONFIG_KEYS = ("text_config", "vision_config", "audio_config")


def strip_null_moe_keys(cfg: dict[str, Any]) -> list[str]:
    """Remove null expert-sizing keys from `cfg` in place (recurses one level
    into known sub-configs). Returns dotted paths of the keys dropped."""
    dropped: list[str] = []
    for key in _NULLABLE_MOE_KEYS:
        if cfg.get(key, "__absent__") is None:
            del cfg[key]
            dropped.append(key)
    for sub in _SUBCONFIG_KEYS:
        if isinstance(cfg.get(sub), dict):
            dropped += [f"{sub}.{k}" for k in strip_null_moe_keys(cfg[sub])]
    return dropped


def strip_null_moe_keys_file(path: str | Path) -> list[str]:
    """Apply `strip_null_moe_keys` to a config.json on disk, rewriting only if
    something changed. Returns the dropped key paths (empty if nothing to do)."""
    path = Path(path)
    cfg = json.loads(path.read_text())
    dropped = strip_null_moe_keys(cfg)
    if dropped:
        path.write_text(json.dumps(cfg, indent=2) + "\n")
    return dropped
