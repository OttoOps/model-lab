"""Merge a fused-MoE QLoRA adapter into the Qwen3.6 text base; emit a GGUF-ready HF dir.

Port of src/model_lab/gemma4_moe_fused/merge.py (see its docstring for the state-dict
merge math and why: LoraMoeFusedLinear.merge() is NotImplementedError upstream). Deltas:

  * default paths are the qwen36 text-fused lineage.
  * config.json needs NO architecture rewrite: our text extract already says
    Qwen3_5MoeForCausalLM and llama.cpp's converter (conversion/qwen.py) registers that
    arch string directly alongside the composite ConditionalGeneration one.

    python -m model_lab.qwen35_moe_fused.merge \
        --base .models/qwen36-35b-a3b-text-fused \
        --adapter .models/qwen36-35b-a3b-sft-kb-v1 \
        --output .models/qwen36-35b-a3b-sft-kb-v1-merged

Output is a standard HF dir ready for: convert_hf_to_gguf.py <output> --outtype bf16.
"""

import argparse
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from model_lab.gemma4_moe_fused.merge import (
    _EXPERT_SUFFIXES,  # noqa: F401  (same fused-key layout; re-exported for tests)
    _delta,
    _load_adapter,
    _module_of,
    _scaling_for,
    _unfuse_key,
)


def merge(
    base_dir: Path, adapter_dir: Path, out_dir: Path, keep_fused: bool = False
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg, A, B = _load_adapter(adapter_dir)
    print(f"adapter: {len(A)} LoRA targets")

    shards = sorted(base_dir.glob("model-*.safetensors")) or sorted(
        base_dir.glob("*.safetensors")
    )
    if not shards:
        raise SystemExit(f"no *.safetensors in {base_dir}")

    merged_keys = 0
    renamed_keys = 0
    new_weight_map = {}
    for shard in shards:
        tensors = {}
        with safe_open(shard, framework="pt") as f:
            meta = f.metadata() or {}
            for key in f.keys():  # noqa: SIM118  # safe_open has keys() but no __iter__
                w = f.get_tensor(key)
                if key in A:
                    s = _scaling_for(_module_of(key), cfg)
                    d = _delta(A[key], B[key], s).to(w.dtype)
                    if d.shape != w.shape:
                        raise SystemExit(
                            f"shape mismatch {key}: base {tuple(w.shape)} "
                            f"vs delta {tuple(d.shape)}"
                        )
                    w = w + d
                    merged_keys += 1
                nk = key if keep_fused else _unfuse_key(key)
                renamed_keys += nk != key
                tensors[nk] = w
                new_weight_map[nk] = shard.name
        save_file(tensors, out_dir / shard.name, metadata={"format": "pt", **meta})
        print(f"  {shard.name}: {len(tensors)} tensors")

    if merged_keys != len(A):
        raise SystemExit(
            f"merged {merged_keys} keys but adapter had {len(A)} - "
            "base/adapter key mismatch"
        )

    index_path = base_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        index["weight_map"] = new_weight_map
        (out_dir / index_path.name).write_text(json.dumps(index, indent=2))

    # config.json copies verbatim in BOTH modes (arch already Qwen3_5MoeForCausalLM).
    for f in base_dir.iterdir():
        if f.suffix == ".safetensors" or f.name == "model.safetensors.index.json":
            continue
        if f.is_file():
            shutil.copy2(f, out_dir / f.name)

    what = "kept fused" if keep_fused else "unfused"
    print(
        f"merged {merged_keys} LoRA targets, {what} {renamed_keys} expert keys "
        f"-> {out_dir}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=".models/qwen36-35b-a3b-text-fused")
    ap.add_argument("--adapter", default=".models/qwen36-35b-a3b-sft-kb-v1")
    ap.add_argument("--output", default=".models/qwen36-35b-a3b-sft-kb-v1-merged")
    ap.add_argument(
        "--keep-fused",
        action="store_true",
        help="keep the fused .weight expert layout (for further 4-bit training) "
        "instead of the unfused GGUF-converter layout",
    )
    args = ap.parse_args()
    merge(
        Path(args.base),
        Path(args.adapter),
        Path(args.output),
        keep_fused=args.keep_fused,
    )


if __name__ == "__main__":
    main()
