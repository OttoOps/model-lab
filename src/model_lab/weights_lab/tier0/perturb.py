from __future__ import annotations

import argparse
import json
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from model_lab.weights_lab import kquant
from model_lab.weights_lab.gguf_io import (
    ShardSet,
    _Deferred,
    _raise_deferred,
    _terminate,
)

DEFAULT_WORK = Path.home() / ".cache" / "weights-lab" / "tier0" / "work"


def nudge(shards: ShardSet, name: str, rel: float, seed: int) -> dict[str, object]:
    """Add Gaussian noise of rel times the tensor's RMS and re-encode it onto the
    tensor's own K-quant grid, so its type, size and offsets stay the same."""
    t = shards.tensor(name)
    raw = shards.read_raw(name)
    values = shards.read_dequantized(name).reshape(-1)
    rms = float(np.sqrt(np.mean(values.astype(np.float64) ** 2)))
    rng = np.random.default_rng(seed)
    noisy = values + rng.normal(0.0, rel * rms, values.shape).astype(np.float32)
    new = kquant.requantize(raw, t.qtype, noisy)
    before = kquant.unpack(raw, t.qtype).codes
    after = kquant.unpack(new, t.qtype).codes
    shards.write_raw(name, new)
    shards.flush()
    return {
        "tensor": name,
        "type": t.qtype.name,
        "rel_noise": rel,
        "seed": seed,
        "rms": rms,
        "codes_changed": float(np.mean(np.asarray(before) != np.asarray(after))),
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m model_lab.weights_lab.tier0.perturb")
    p.add_argument("source", type=Path, help="stock GGUF shard to copy")
    p.add_argument("--tensor", default="blk.20.ffn_down_shexp.weight")
    p.add_argument("--rel", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    p.add_argument("--screen-out", type=Path, help="screen the copy and write here")
    p.add_argument("--keep", action="store_true", help="keep the working copy")
    args = p.parse_args(argv)
    signals = (signal.SIGTERM, signal.SIGINT)
    previous = {s: signal.getsignal(s) for s in signals}
    for s in signals:
        signal.signal(s, _terminate)
    try:
        return _run(args)
    finally:
        _Deferred.active, _Deferred.signum = False, 0
        for s, handler in previous.items():
            signal.signal(s, signal.SIG_DFL if handler is None else handler)


def _run(args: argparse.Namespace) -> int:
    shards: ShardSet | None = None
    _Deferred.active, _Deferred.signum = True, 0
    try:
        shards = ShardSet.working_copy([args.source], args.work_dir)
        _raise_deferred()
        info = nudge(shards, args.tensor, args.rel, args.seed)
        shards.close()
        copy = shards.paths[0]
        info["copy"] = str(copy)
        print(json.dumps(info), flush=True)
        if args.screen_out is not None:
            from model_lab.weights_lab.tier0.__main__ import main as tier0_main

            rc = tier0_main(["screen", str(copy), "--out", str(args.screen_out)])
            if rc:
                return rc
            (args.screen_out / "perturbation.json").write_text(
                json.dumps(info | {"copy": copy.name}, indent=1) + "\n"
            )
    finally:
        _Deferred.active = True
        try:
            if shards is not None and not args.keep:
                left = shards.remove()
                print(
                    json.dumps(
                        {
                            "removed": str(shards.work_dir),
                            "left": [str(x) for x in left],
                        }
                    ),
                    flush=True,
                )
        finally:
            _raise_deferred()
    return 0


if __name__ == "__main__":
    sys.exit(main())
