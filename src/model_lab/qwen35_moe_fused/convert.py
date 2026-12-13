"""Extract the Qwen3.6-35B-A3B text tower and rename expert keys for MoeFusedLinear.

Two transforms in one shard-streaming pass (peak RAM = one tensor, not the model):

  * text-tower extract: `model.language_model.X` -> `model.X`; keep `lm_head.*`; drop
    `model.visual.*` (vision encoder) and, unless --keep-mtp, `mtp.*` (multi-token-
    prediction head) - the librarian/medpolicy line is text-only, and
    Qwen3_5MoeForCausalLM (model_type qwen3_5_moe_text) is the natively mapped
    AutoModelForCausalLM class.
  * expert key rename: `...experts.gate_up_proj` -> `...experts.gate_up_proj.weight`
    (same for down_proj) so the tensors load into MoeFusedLinear submodules. Qwen is
    ALREADY in the (E, out, in) layout MoeFusedLinear expects - values untouched.

--keep-mtp retains `mtp.*` verbatim (no text-tower reprefix; the head is a sibling of
`model.`, not a child). The rename above still applies to its experts, which is what
lets the W4A16 quantizer unfuse them exactly like the body's: vLLM's Qwen3_5MoeMTP
takes the per-expert `experts.N.gate_proj.*` form, remapping `mtp.` -> `model.` at
load. Training drops the head (MoeFusedLinear has no MTP module), so this is off by
default; serving wants it for `--speculative-config '{"method":"mtp",...}'`.

    python -m model_lab.qwen35_moe_fused.convert <src_hf_dir> <dst_fused_dir> \
        [--keep-mtp]
"""

import json
import shutil
import sys
from pathlib import Path
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file

RENAME_SUFFIXES = (".experts.gate_up_proj", ".experts.down_proj")
DROP_PREFIXES = ("model.visual.",)
MTP_PREFIX = "mtp."
TEXT_PREFIX = "model.language_model."


def _new_key(key: str, keep_mtp: bool = False) -> str | None:
    if key.startswith(DROP_PREFIXES):
        return None
    if key.startswith(MTP_PREFIX):
        if not keep_mtp:
            return None
    elif key.startswith(TEXT_PREFIX):
        key = "model." + key[len(TEXT_PREFIX) :]
    for suf in RENAME_SUFFIXES:
        if key.endswith(suf):
            return key + ".weight"
    return key


def _text_config(src: Path, keep_mtp: bool = False) -> dict[str, Any]:
    full = json.loads((src / "config.json").read_text())
    cfg: dict[str, Any] = full["text_config"]
    cfg["architectures"] = ["Qwen3_5MoeForCausalLM"]
    cfg["model_type"] = "qwen3_5_moe_text"
    cfg["tie_word_embeddings"] = full.get("tie_word_embeddings", False)
    cfg["transformers_version"] = full.get("transformers_version")
    if not keep_mtp:
        # Don't advertise a head we just dropped: vLLM's Qwen3_5MTP convertor sizes the
        # draft off this field, so leaving it at 1 makes a weightless checkpoint look
        # MTP-capable and fails at load instead of at config time.
        cfg["mtp_num_hidden_layers"] = 0
    return cfg


def convert(src: Path, dst: Path, keep_mtp: bool = False) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no *.safetensors in {src}")

    renamed = dropped = 0
    weight_map = {}
    total_size = 0
    for shard in shards:
        tensors = {}
        with safe_open(shard, framework="pt") as f:
            metadata = f.metadata() or {}
            for key in f.keys():  # noqa: SIM118  # safe_open has keys() but no __iter__
                nk = _new_key(key, keep_mtp)
                if nk is None:
                    dropped += 1
                    continue
                renamed += nk != key
                t = f.get_tensor(key)
                tensors[nk] = t
                weight_map[nk] = shard.name
                total_size += t.numel() * t.element_size()
        if tensors:
            save_file(tensors, dst / shard.name, metadata={"format": "pt", **metadata})
        print(f"  {shard.name}: {len(tensors)} tensors kept")

    (dst / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2
        )
    )
    (dst / "config.json").write_text(json.dumps(_text_config(src, keep_mtp), indent=2))

    # Copy tokenizer / generation config / everything non-weight, non-config.
    for f in src.iterdir():
        if f.suffix == ".safetensors" or f.name in (
            "model.safetensors.index.json",
            "config.json",
        ):
            continue
        if f.is_file():
            shutil.copy2(f, dst / f.name)

    kept = "kept mtp head" if keep_mtp else "dropped mtp head"
    print(f"Renamed {renamed} expert keys, dropped {dropped} keys ({kept}) -> {dst}")


if __name__ == "__main__":
    keep_mtp = "--keep-mtp" in sys.argv
    pos = [a for a in sys.argv[1:] if a != "--keep-mtp"]
    if len(pos) != 2:
        raise SystemExit(
            "usage: python -m model_lab.qwen35_moe_fused.convert "
            "<src_hf_dir> <dst_fused_dir> [--keep-mtp]"
        )
    convert(Path(pos[0]), Path(pos[1]), keep_mtp)
