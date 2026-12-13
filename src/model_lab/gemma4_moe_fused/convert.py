"""Rename gemma-4 expert keys so they load into MoeFusedLinear modules.

The fused module stores each expert tensor as `MoeFusedLinear.weight`, so the checkpoint
key `...experts.gate_up_proj` must become `...experts.gate_up_proj.weight` (same for
down_proj). gemma is ALREADY in the (E, out, in) layout MoeFusedLinear expects, so this
is a pure key rename - tensor values are untouched. All other files are copied verbatim.

    python -m model_lab.gemma4_moe_fused.convert <src_hf_dir> <dst_fused_dir>
"""

import json
import shutil
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

RENAME_SUFFIXES = (".experts.gate_up_proj", ".experts.down_proj")


def _new_key(key: str) -> str:
    for suf in RENAME_SUFFIXES:
        if key.endswith(suf):
            return key + ".weight"
    return key


def convert(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no *.safetensors in {src}")

    renamed = 0
    for shard in shards:
        tensors = {}
        with safe_open(shard, framework="pt") as f:
            metadata = f.metadata() or {}
            for key in f.keys():  # noqa: SIM118  # safe_open has keys() but no __iter__
                nk = _new_key(key)
                renamed += nk != key
                tensors[nk] = f.get_tensor(key)
        save_file(tensors, dst / shard.name, metadata={"format": "pt", **metadata})
        print(f"  {shard.name}: {len(tensors)} tensors")

    # Rewrite the weight_map in the index with renamed keys.
    index_path = src / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        index["weight_map"] = {_new_key(k): v for k, v in index["weight_map"].items()}
        (dst / index_path.name).write_text(json.dumps(index, indent=2))

    # Copy config / tokenizer / everything non-weight.
    for f in src.iterdir():
        if f.suffix == ".safetensors" or f.name == "model.safetensors.index.json":
            continue
        if f.is_file():
            shutil.copy2(f, dst / f.name)

    print(f"Renamed {renamed} expert keys across {len(shards)} shards -> {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(
            "usage: python -m model_lab.gemma4_moe_fused.convert <src_hf_dir> "
            "<dst_fused_dir>"
        )
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
