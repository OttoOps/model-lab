"""Generate kill-test trajectories through the live librarian.

KB_TRACE_DIR must be set.

Usage: .venv/bin/python -m model_lab.opsd.gen_traj --asks ASKS.json \
    --out runs/opsd-killtest/traj
"""

import argparse
import json
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any, cast


def ask(url: str, question: str, timeout: float = 700.0) -> dict[str, Any]:
    body = json.dumps({"question": question, "timeout": 600}).encode()
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return cast(dict[str, Any], json.loads(r.read()))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--asks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--url", default="http://127.0.0.1:8800/ask")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.jsonl"
    done = set()
    if index_path.exists():
        done = {json.loads(line)["ask_idx"] for line in open(index_path)}  # noqa: SIM115  # see #4

    asks = json.loads(Path(args.asks).read_text())
    for i, a in enumerate(asks):
        if i in done:
            continue
        t0 = time.time()
        try:
            res = ask(args.url, a["question"])
        except Exception as e:  # noqa: BLE001 - record and continue; index shows the gap
            print(f"{i} ERROR {e}", flush=True)
            continue
        tf = res.get("trace_file")
        if not tf:
            raise SystemExit(
                f"ask {i}: no trace_file - is KB_TRACE_DIR set on the librarian?"
            )
        local = out / f"ask{i:02d}.jsonl"
        shutil.copy(tf, local)
        with open(index_path, "a") as f:
            json.dump(
                {
                    "ask_idx": i,
                    "src": a["src"],
                    "covered": a["covered"],
                    "question": a["question"],
                    "gold_ids": a["gold_ids"],
                    "trace": str(local),
                    "answer": res.get("answer", ""),
                    "citations": res.get("citations", []),
                    "elapsed_s": round(time.time() - t0, 1),
                },
                f,
            )
            f.write("\n")
        print(f"{i + 1}/{len(asks)} {a['src']} {round(time.time() - t0)}s", flush=True)


if __name__ == "__main__":
    main()
