from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

CARD_MIB = 32607


def parse_used_mib(line: str) -> int | None:
    text = line.strip().split(",")[0].strip()
    if text.endswith("MiB"):
        text = text[:-3].strip()
    return int(text) if text.isdigit() else None


def parse_apps(text: str) -> dict[int, int]:
    out: dict[int, int] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            used = parse_used_mib(parts[-1])
            if used is not None:
                out[int(parts[0])] = used
    return out


def query_used_mib() -> int:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    used = parse_used_mib(out)
    if used is None:
        raise RuntimeError(f"cannot parse nvidia-smi output {out!r}")
    return used


def query_apps() -> dict[int, int]:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return parse_apps(out)


def peak_in_window(
    samples: Sequence[tuple[float, int]], start: float, end: float
) -> int | None:
    inside = [mib for t, mib in samples if start <= t <= end]
    return max(inside) if inside else None


@dataclass
class VramSampler:
    interval_ms: int = 100
    samples: list[tuple[float, int]] = field(default_factory=list)
    _proc: subprocess.Popen[str] | None = None
    _thread: threading.Thread | None = None

    def start(self) -> VramSampler:
        self._proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
                f"--loop-ms={self.interval_ms}",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        return self

    def _read(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            used = parse_used_mib(line)
            if used is not None:
                self.samples.append((time.time(), used))

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            self._proc.wait(timeout=10)
        if self._thread is not None:
            self._thread.join(timeout=10)

    def peak(self, start: float, end: float) -> int | None:
        return peak_in_window(self.samples, start, end)


def desktop_baseline(n: int = 5, gap_s: float = 0.2) -> int:
    values: list[int] = []
    for _ in range(n):
        values.append(query_used_mib())
        time.sleep(gap_s)
    return sorted(values)[len(values) // 2]


def other_apps_mib(apps: Mapping[int, int], own: Iterable[int]) -> int:
    skip = set(own)
    return sum(mib for pid, mib in apps.items() if pid not in skip)
