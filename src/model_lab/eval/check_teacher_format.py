"""Blocking format gate for teacher raw trajectory files (spec: v0.5, Task 3/5).

The student trains on the prehend REPL dialect. Any native tool-call or template
marker leaking from the teacher is the 19B `<|tool_call>` poison; a file with no
```repl fence at all means the teacher ignored the dialect entirely.
"""

from __future__ import annotations

import sys
from pathlib import Path

FORBIDDEN = [
    "<tool_call>",
    "</tool_call>",
    "<|tool_call>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
]


def scan_text(text: str) -> list[str]:
    violations = [f"forbidden marker: {m}" for m in FORBIDDEN if m in text]
    if "```repl" not in text:
        violations.append("no ```repl fence anywhere in output")
    return violations


def main() -> int:
    failed = False
    for arg in sys.argv[1:]:
        text = Path(arg).read_text(errors="replace")
        violations = scan_text(text)
        status = "PASS" if not violations else "FAIL"
        print(f"{status} {arg}")
        for v in violations:
            print(f"  {v}")
        failed = failed or bool(violations)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
