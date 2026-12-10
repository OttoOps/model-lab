from __future__ import annotations

import argparse
import json
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

from model_lab.weights_lab.hashing import DEFAULT_CACHE, HashCache
from model_lab.weights_lab.manifest import (
    DEFAULT_MANIFEST,
    ManifestError,
    load_manifest,
)
from model_lab.weights_lab.tier0 import sources
from model_lab.weights_lab.tier0.build import BuildError
from model_lab.weights_lab.tier0.config import DEFAULT_CONFIG, ConfigError, load_config
from model_lab.weights_lab.tier0.runner import TapError
from model_lab.weights_lab.tier0.screen import (
    Context,
    ScreenError,
    baseline,
    prepare,
    screen,
)
from model_lab.weights_lab.tier0.sources import SourceError
from model_lab.weights_lab.tier0.tapio import TapFormatError

REPO = Path(__file__).resolve().parents[4]
DEFAULT_STOCK_OUT = REPO / "docs/weights-lab/tier0/stock"


def _terminate(signum: int, frame: object) -> None:
    raise SystemExit(128 + signum)


def main(argv: Sequence[str] | None = None) -> int:
    if signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
        signal.signal(signal.SIGTERM, _terminate)
    try:
        return _main(argv)
    except (
        BuildError,
        ConfigError,
        ManifestError,
        ScreenError,
        SourceError,
        TapError,
        TapFormatError,
    ) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _main(argv: Sequence[str] | None) -> int:
    parser = argparse.ArgumentParser(prog="python -m model_lab.weights_lab.tier0")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--items", help="comma-separated self-contrast item ids (default: the config's)"
    )
    parser.add_argument(
        "--no-lane",
        action="store_true",
        help="run llama-tap without its own gpu-policy run, for a caller that "
        "already holds the lane",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="check every tier-0 source against its manifest pin")
    sub.add_parser(
        "build", help="tokenize the sources and write the tap spec (CPU only)"
    )
    b = sub.add_parser("baseline", help="score stock and store its reference")
    b.add_argument("--out", type=Path, default=DEFAULT_STOCK_OUT)
    b.add_argument(
        "--bf16", action="store_true", help="also run the short-window KLD against BF16"
    )
    s = sub.add_parser(
        "screen", help="screen a candidate GGUF against the stock baseline"
    )
    s.add_argument("candidate", type=Path, help="first GGUF shard of the candidate")
    s.add_argument(
        "--shard",
        type=Path,
        action="append",
        help="extra shards (default: stock's engram)",
    )
    s.add_argument(
        "--out", type=Path, help="report directory (default: the run's state dir)"
    )
    s.add_argument(
        "--bf16", action="store_true", help="also run the short-window KLD against BF16"
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.items is not None:
        cfg = cfg.with_items(
            tuple(i.strip() for i in args.items.split(",") if i.strip())
        )
    manifest = load_manifest(args.manifest)
    cache = HashCache(args.cache)
    ctx = Context(cfg, manifest, cache, lane=not args.no_lane)

    if args.command == "verify":
        ids = sorted(
            {cfg.traces.dataset, cfg.bf16.dataset, *(s.dataset for s in cfg.slices)}
        )
        for d in ids:
            for line in sources.verify(sources.dataset(manifest, d), cache):
                print(f"ok {d} {line}")
        return 0
    if args.command == "build":
        spec, state, _ = prepare(ctx)
        print(
            json.dumps(
                {
                    "state": str(state),
                    "sequences": len(spec.seqs),
                    "max_len": spec.max_len(),
                    "skipped": spec.skipped,
                }
            )
        )
        return 0
    if args.command == "baseline":
        report = baseline(ctx, args.out, args.bf16)
        print(f"wrote {args.out}/report.md ({report['timing_s']['total']} s)")
        return 0
    report = screen(ctx, args.candidate.resolve(), args.shard, args.out, args.bf16)
    total, changed = report["timing_s"]["total"], report["changed"]["changed"]
    print(f"wrote {report['out']}/report.md ({total} s); changed={changed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
