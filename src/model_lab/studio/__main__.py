from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

from .server import make_server


def main() -> None:
    ap = argparse.ArgumentParser(description="Trajectory Studio")
    ap.add_argument("--root", type=Path, default=Path("trajectories"))
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    if not args.root.is_dir():
        raise SystemExit(f"root is not a directory: {args.root}")
    server = make_server(args.root, args.port)
    print(
        f"Trajectory Studio: http://127.0.0.1:{server.server_address[1]}/"
        f"  root={args.root.resolve()}"
    )
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()
