from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from model_lab.weights_lab.hashing import DEFAULT_CACHE, HashCache, sha256_file
from model_lab.weights_lab.manifest import (
    DEFAULT_MANIFEST,
    FAILING,
    Manifest,
    load_manifest,
    verify_files,
)
from model_lab.weights_lab.prompts import (
    ALL_CASES,
    DEPTHS,
    WARMUP,
    Case,
    archival_prompt,
    blocks_for,
    depth_request,
)
from model_lab.weights_lab.serve import (
    SERVER_PROFILES,
    ServerProfile,
    bench_command,
    server_command,
)
from model_lab.weights_lab.timings import RequestTimings
from model_lab.weights_lab.vram import (
    VramSampler,
    desktop_baseline,
    other_apps_mib,
    query_apps,
)

BUILD = Path.home() / ".cache/weights-lab/llama.cpp-8e0ada4d3/build/bin"
CANONICAL_LOG = Path("/tmp/llama-server.log")
QUIESCE = Path(__file__).parent / "bench/qwen4-bench/linux/bench_quiesce.sh"
DEFAULT_PORT = 8092
DEPTH_SLACK = 256
LOAD_MAX = float(os.environ.get("WEIGHTS_LAB_LOAD_MAX", "4"))
CONTENDED_EXIT = 3
RESERVED_PORTS = frozenset({8080, 8084})
HASH_CACHE = DEFAULT_CACHE
EMBED_UNIT = "localai-llama-embed-gpu.service"
OOM_MARKERS = ("out of memory",)
OOM_RECOVERED = "using host copies"


def parse_stat(text: str) -> tuple[str, int]:
    rest = text[text.rindex(")") + 2 :].split()
    return rest[0], int(rest[1])


def foreign_runnable(root: int, proc: Path = Path("/proc")) -> int:
    parent: dict[int, int] = {}
    running: list[int] = []
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            _, ppid = parse_stat((entry / "stat").read_text())
            parent[pid] = ppid
            for task in (entry / "task").iterdir():
                state, _ = parse_stat((task / "stat").read_text())
                if state == "R":
                    running.append(pid)
        except (OSError, ValueError, IndexError):
            continue

    def own(pid: int) -> bool:
        seen = 0
        while pid > 1 and seen < 64:
            if pid == root:
                return True
            pid = parent.get(pid, 0)
            seen += 1
        return False

    return sum(1 for pid in running if not own(pid))


class LoadSampler:
    def __init__(self, interval_s: float = 2.0) -> None:
        self.interval_s = interval_s
        self.before = os.getloadavg()
        self.root = os.getpid()
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.samples.append(foreign_runnable(self.root))

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=10)
        mean = sum(self.samples) / len(self.samples) if self.samples else 0.0
        return {
            "before": self.before,
            "after": os.getloadavg(),
            "foreign_runnable_mean": mean,
            "foreign_runnable_max": max(self.samples, default=0),
            "max_allowed": LOAD_MAX,
            "contended": mean >= LOAD_MAX,
        }


@dataclass(frozen=True)
class Arm:
    label: str
    model: str
    drafter: str | None

    @classmethod
    def parse(cls, label: str, spec: str) -> Arm:
        model, _, drafter = spec.partition(":")
        return cls(label, model, drafter or None)


@dataclass(frozen=True)
class Session:
    path: Path
    profile: str
    server: Path
    bench: Path
    arms: tuple[Arm, Arm]
    port: int
    bench_reps: int
    manifest: Path
    pins: tuple[Any, ...] = ()

    def arm(self, label: str) -> Arm:
        return next(a for a in self.arms if a.label == label)

    @classmethod
    def load(cls, path: Path) -> Session:
        raw = json.loads((path / "session.json").read_text())
        arms = tuple(Arm(**a) for a in raw["arms"])
        assert len(arms) == 2
        check_port(int(raw["port"]))
        return cls(
            path=path,
            profile=raw["profile"]["name"],
            server=Path(raw["binaries"]["llama-server"]["path"]),
            bench=Path(raw["binaries"]["llama-bench"]["path"]),
            arms=(arms[0], arms[1]),
            port=int(raw["port"]),
            bench_reps=int(raw["bench_reps"]),
            manifest=Path(raw["manifest"]),
            pins=tuple(raw.get("pins") or ()),
        )


def ab_schedule(n_pairs: int) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    out: list[tuple[tuple[str, str], tuple[str, str]]] = []
    for i in range(n_pairs):
        a, b = ("a", f"a{i}"), ("b", f"b{i}")
        out.append((a, b) if i % 2 == 0 else (b, a))
    return out


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _git_head(path: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _binary_info(path: Path) -> dict[str, Any]:
    build = path.parent.parent.parent
    commit = build / "SOURCE_COMMIT"
    patch = build / "PATCH_SHA256"
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "source_commit": commit.read_text().strip() if commit.exists() else None,
        "patch_sha256": patch.read_text().strip() if patch.exists() else None,
    }


def check_port(port: int) -> None:
    if not 1 <= port <= 65535:
        raise ValueError(f"port {port} is out of range")
    if port in RESERVED_PORTS:
        raise ValueError(f"port {port} belongs to the shared inference services")


def arm_pins(manifest: Manifest, arm: Arm) -> list[list[str]]:
    ids = [arm.model] + ([arm.drafter] if arm.drafter else [])
    return [
        [str(f.path), f.sha256] for i in ids for f in manifest.model(i).load_files()
    ]


def verify_arms(manifest: Manifest, arms: Sequence[Arm]) -> None:
    ids = {i for a in arms for i in (a.model, a.drafter) if i}
    files = [f for i in sorted(ids) for f in manifest.model(i).load_files()]
    bad = [
        c
        for c in verify_files(manifest, HashCache(HASH_CACHE), files)
        if c.status in FAILING
    ]
    if bad:
        raise ValueError(
            "; ".join(f"{c.file.path}: {c.status} {c.detail}" for c in bad)
        )


def init_session(
    path: Path,
    profile: str,
    arms: tuple[Arm, Arm],
    server: Path,
    bench: Path,
    port: int,
    bench_reps: int,
    manifest_path: Path,
) -> None:
    check_port(port)
    manifest = load_manifest(manifest_path)
    verify_arms(manifest, arms)
    identity = {
        "profile": profile,
        "arms": [asdict(a) for a in arms],
        "pins": [arm_pins(manifest, a) for a in arms],
    }
    if (path / "session.json").exists():
        raw = json.loads((path / "session.json").read_text())
        stored = {
            "profile": raw["profile"]["name"],
            "arms": raw["arms"],
            "pins": raw.get("pins"),
        }
        if stored != identity:
            raise ValueError(
                f"{path} holds a different session: {stored} != {identity}"
            )
        return
    path.mkdir(parents=True, exist_ok=True)
    (path / "raw").mkdir(exist_ok=True)
    session = {
        "created": _now(),
        "profile": SERVER_PROFILES[profile].as_dict(),
        "arms": identity["arms"],
        "pins": identity["pins"],
        "binaries": {
            "llama-server": _binary_info(server),
            "llama-bench": _binary_info(bench),
        },
        "port": port,
        "bench_reps": bench_reps,
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "depths": list(DEPTHS),
        "cases": [
            {"name": c.name, "depth": c.depth, "greedy": c.greedy} for c in ALL_CASES
        ],
        "model_lab_commit": _git_head(Path(__file__).parent),
    }
    (path / "session.json").write_text(json.dumps(session, indent=2) + "\n")


def _fadvise(paths: Sequence[Path], advice: int) -> None:
    for p in paths:
        if p.exists():
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, advice)
            finally:
                os.close(fd)


def warm_file(path: Path, threads: int = 8, chunk: int = 64 << 20) -> float:
    size = path.stat().st_size
    t0 = time.time()

    def read(off: int) -> None:
        fd = os.open(path, os.O_RDONLY)
        try:
            end = min(off + chunk, size)
            pos = off
            while pos < end:
                data = os.pread(fd, min(1 << 20, end - pos), pos)
                if not data:
                    break
                pos += len(data)
        finally:
            os.close(fd)

    with ThreadPoolExecutor(max_workers=threads) as ex:
        list(ex.map(read, range(0, size, chunk)))
    return time.time() - t0


def _tee(src: TextIO, sinks: Sequence[TextIO]) -> None:
    for line in src:
        for s in sinks:
            s.write(line)
            s.flush()


def _http(port: int, path: str, payload: Any | None, timeout: float) -> Any:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _healthy(port: int) -> bool:
    try:
        _http(port, "/health", None, 2)
        return True
    except OSError:
        return False


def _serves(port: int, alias: str) -> bool:
    models = _http(port, "/v1/models", None, 5).get("data", [])
    return any(m.get("id") == alias or alias in m.get("aliases", []) for m in models)


def _embed_resident() -> bool:
    return (
        subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", EMBED_UNIT], check=False
        ).returncode
        == 0
    )


def fatal_oom(log: str) -> bool:
    lines = log.splitlines()
    return any(
        any(m in line for m in OOM_MARKERS)
        and not any(OOM_RECOVERED in later for later in lines[i + 1 : i + 4])
        for i, line in enumerate(lines)
    )


def _write_failure(
    raw: Path, tag: str, arm: Arm, error: BaseException, log_path: Path, exited: bool
) -> None:
    log = log_path.read_text(errors="replace") if log_path.exists() else ""
    record = {
        "kind": "server-failure",
        "tag": tag,
        "arm": asdict(arm),
        "finished": _now(),
        "error": str(error),
        "server_exited": exited,
        "oom": exited and fatal_oom(log),
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    (raw / f"failure-server-{tag}.{stamp}.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )


def _renice(pid: int) -> None:
    tids = [t for t in os.listdir(f"/proc/{pid}/task")]
    subprocess.run(
        ["sudo", "-n", "renice", "-n", "-5", "-p", *tids],
        capture_output=True,
        check=False,
    )


def run_cases(port: int, out: Path, cases: Sequence[Case] = ALL_CASES) -> None:
    def tokens(text: str) -> int:
        return len(_http(port, "/tokenize", {"content": text}, 120)["tokens"])

    one, three = tokens(archival_prompt(1)), tokens(archival_prompt(3))
    block_tokens = (three - one) // 2
    head_tokens = one - block_tokens
    _http(port, "/v1/chat/completions", WARMUP, 90)
    results: list[dict[str, Any]] = []
    for case in cases:
        n_blocks = None
        if case.request is not None:
            req = case.request
        else:
            assert case.target_tokens is not None
            n_blocks = blocks_for(
                case.target_tokens, head_tokens, block_tokens, DEPTH_SLACK
            )
            req = depth_request(n_blocks)
        start = time.time()
        resp = _http(port, "/v1/chat/completions", req, 3600)
        end = time.time()
        results.append(
            {
                "case": case.name,
                "depth": case.depth,
                "greedy": case.greedy,
                "n_blocks": n_blocks,
                "start": start,
                "end": end,
                "timings": RequestTimings.from_response(resp).as_dict(),
            }
        )
    out.write_text(
        json.dumps(
            {
                "block_tokens": block_tokens,
                "head_tokens": head_tokens,
                "cases": results,
            },
            indent=2,
        )
    )


class Server:
    """A llama-server started by `serving`: start waits until it is healthy and
    answers as alias."""

    def __init__(
        self,
        cmd: Sequence[str],
        env: Mapping[str, str],
        port: int,
        alias: str,
        logs: Sequence[TextIO],
        timeout_s: float,
        cwd: Path | None = None,
    ) -> None:
        self.cmd = list(cmd)
        self.cwd = cwd
        self.env = dict(env)
        self.port = port
        self.alias = alias
        self.logs = logs
        self.timeout_s = timeout_s
        self.proc: subprocess.Popen[str] | None = None
        self._tee: threading.Thread | None = None

    def start(self) -> float:
        if _healthy(self.port):
            raise RuntimeError(f"port {self.port} is already serving")
        t_launch = time.time()
        self.proc = proc = subprocess.Popen(
            self.cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=self.env,
            cwd=self.cwd,
        )
        assert proc.stdout is not None
        self._tee = threading.Thread(
            target=_tee, args=(proc.stdout, self.logs), daemon=True
        )
        self._tee.start()
        while not _healthy(self.port):
            if proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited {proc.returncode}, see {self.logs[0].name}"
                )
            if time.time() - t_launch > self.timeout_s:
                raise RuntimeError("llama-server health timeout")
            time.sleep(1)
        if proc.poll() is not None:
            raise RuntimeError(
                f"llama-server exited {proc.returncode}, see {self.logs[0].name}"
            )
        if not _serves(self.port, self.alias):
            raise RuntimeError(f"port {self.port} answers, but not as {self.alias}")
        return time.time() - t_launch

    def exited(self) -> bool:
        return self.proc is not None and self.proc.poll() is not None

    def drain(self) -> None:
        if self._tee is not None:
            self._tee.join(timeout=10)
        for f in self.logs:
            f.flush()

    def stop(self) -> None:
        proc = self.proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if self._tee is not None:
            self._tee.join(timeout=10)


@contextlib.contextmanager
def serving(
    cmd: Sequence[str],
    env: Mapping[str, str],
    port: int,
    alias: str,
    log_path: Path,
    timeout_s: float = 900,
    cwd: Path | None = None,
) -> Iterator[Server]:
    """A Server whose output goes to log_path and the canonical log, stopped on
    exit. The caller starts it, so a failed start is still inside the block."""
    with open(log_path, "w") as own, open(CANONICAL_LOG, "a") as canonical:
        server = Server(cmd, env, port, alias, (own, canonical), timeout_s, cwd)
        try:
            yield server
        finally:
            server.stop()


def run_server_arm(
    session: Session, manifest: Manifest, arm: Arm, tag: str, quiesce: bool
) -> dict[str, Any]:
    profile: ServerProfile = SERVER_PROFILES[session.profile]
    model = manifest.model(arm.model)
    drafter = manifest.model(arm.drafter) if arm.drafter else None
    engram = [f.path for f in model.load_files() if f.role == "engram"]
    evict = [p for p in model.load if p not in engram] + (
        list(drafter.load) if drafter else []
    )
    raw = session.path / "raw"
    log_path = raw / f"server-{tag}.log"
    cases_path = raw / f"cases-{tag}.json"
    if _healthy(session.port):
        raise RuntimeError(f"port {session.port} is already serving")

    _fadvise(evict, os.POSIX_FADV_DONTNEED)
    embed = _embed_resident()
    desktop = desktop_baseline()
    apps_before = set(query_apps())
    sampler = VramSampler().start()
    alias = f"wl-{tag}-{os.getpid()}"
    cmd = server_command(session.server, profile, model, drafter, session.port, alias)
    env = {**os.environ, **profile.env}
    try:
        with serving(cmd, env, session.port, alias, log_path) as server:
            try:
                load_s = server.start()
                assert server.proc is not None
                _fadvise(evict, os.POSIX_FADV_DONTNEED)
                warm_s = sum(warm_file(p) for p in engram)
                vram_loaded = desktop_baseline(3, 0.1)
                _renice(server.proc.pid)
                child = [
                    sys.executable,
                    "-m",
                    "model_lab.weights_lab.speedrun",
                    "cases",
                    "--port",
                    str(session.port),
                    "--out",
                    str(cases_path),
                ]
                load = LoadSampler()
                try:
                    subprocess.run(
                        _quiesced(child, quiesce),
                        check=True,
                        cwd=Path(__file__).parents[3],
                    )
                finally:
                    loadavg = load.stop()
                embed = embed and _embed_resident()
                apps = query_apps()
            except BaseException as e:
                server.drain()
                _write_failure(raw, tag, arm, e, log_path, server.exited())
                raise
    finally:
        sampler.stop()

    server_apps = {pid: mib for pid, mib in apps.items() if pid not in apps_before}
    cases = json.loads(cases_path.read_text())
    for c in cases["cases"]:
        c["vram_peak_mib"] = sampler.peak(c["start"], c["end"])
    record = {
        "kind": "server",
        "tag": tag,
        "arm": asdict(arm),
        "finished": _now(),
        "command": cmd,
        "env": dict(profile.env),
        "load_s": load_s,
        "engram_warm_s": warm_s,
        "loadavg": loadavg,
        "vram": {
            "desktop_mib": desktop,
            "embed_resident": embed,
            "loaded_mib": vram_loaded,
            "server_apps_mib": server_apps,
            "other_apps_mib": other_apps_mib(apps, server_apps),
            "run_peak_mib": max((m for _, m in sampler.samples), default=None),
        },
        **cases,
    }
    (raw / f"server-{tag}.json").write_text(json.dumps(record, indent=2) + "\n")
    cases_path.unlink()
    return record


def parse_bench_json(text: str) -> list[dict[str, Any]]:
    rows = json.loads(text)
    return [
        {
            "test": f"pp{r['n_prompt']}" if r["n_prompt"] > 0 else f"tg{r['n_gen']}",
            "n_prompt": r["n_prompt"],
            "n_gen": r["n_gen"],
            "n_depth": r["n_depth"],
            "samples_ts": r["samples_ts"],
            "avg_ts": r["avg_ts"],
            "stddev_ts": r["stddev_ts"],
        }
        for r in rows
    ]


def _quiesced(cmd: list[str], quiesce: bool) -> list[str]:
    if quiesce and QUIESCE.exists():
        return ["bash", str(QUIESCE), "run", "--max-secs=1200", "--", *cmd]
    return cmd


def run_bench_arm(
    session: Session, manifest: Manifest, arm: Arm, tag: str, quiesce: bool
) -> dict[str, Any]:
    profile = SERVER_PROFILES[session.profile]
    model = manifest.model(arm.model)
    raw = session.path / "raw"
    cmd = bench_command(
        session.bench, profile, model, DEPTHS, 512, 128, session.bench_reps
    )
    desktop = desktop_baseline()
    sampler = VramSampler().start()
    load = LoadSampler()
    t0 = time.time()
    with open(raw / f"bench-{tag}.log", "w") as err:
        try:
            out = subprocess.run(
                _quiesced(cmd, quiesce),
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
                check=True,
            )
        finally:
            sampler.stop()
            loadavg = load.stop()
    record = {
        "kind": "llama-bench",
        "tag": tag,
        "arm": asdict(arm),
        "finished": _now(),
        "command": cmd,
        "wall_s": time.time() - t0,
        "loadavg": loadavg,
        "vram": {
            "desktop_mib": desktop,
            "run_peak_mib": max((m for _, m in sampler.samples), default=None),
        },
        "results": parse_bench_json(out.stdout),
    }
    (raw / f"bench-{tag}.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def wait_quiet(max_mean: float, timeout_s: float, window: int = 5) -> bool:
    deadline = time.time() + timeout_s
    root = os.getpid()
    while True:
        samples = []
        for _ in range(window):
            samples.append(foreign_runnable(root))
            time.sleep(1)
        mean = sum(samples) / len(samples)
        if mean < max_mean:
            return True
        if time.time() > deadline:
            print(
                f"[speedrun] still {mean:.1f} foreign runnable threads, running anyway",
                flush=True,
            )
            return False
        time.sleep(10)


def set_aside_contended(raw: Path, prefix: str, tags: Sequence[str]) -> None:
    dest = raw / "contended"
    dest.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    for tag in tags:
        for ext in ("json", "log"):
            src = raw / f"{prefix}-{tag}.{ext}"
            if src.exists():
                src.rename(dest / f"{prefix}-{tag}.{stamp}.{ext}")


def _stored_pair(
    raw: Path, kind: str, tags: Sequence[str]
) -> list[dict[str, Any]] | None:
    paths = [raw / f"{kind}-{t}.json" for t in tags]
    if not all(p.exists() for p in paths):
        return None
    return [json.loads(p.read_text()) for p in paths]


def _contended(record: dict[str, Any]) -> bool:
    return bool(record.get("loadavg", {}).get("contended", False))


def pair_done(session: Session, index: int, kind: str) -> bool:
    tags = [t for _, t in ab_schedule(index + 1)[index]]
    stored = _stored_pair(session.path / "raw", kind, tags)
    return stored is not None and not any(_contended(r) for r in stored)


def run_pair(session: Session, index: int, kind: str, quiesce: bool) -> int:
    raw = session.path / "raw"
    all_tags = [t for _, t in ab_schedule(index + 1)[index]]
    if pair_done(session, index, kind):
        return 0
    if _stored_pair(raw, kind, all_tags) is not None:
        set_aside_contended(raw, kind, all_tags)
    manifest = load_manifest(session.manifest)
    if [arm_pins(manifest, a) for a in session.arms] != list(session.pins):
        raise ValueError(
            f"{session.path} was started with other pins than the manifest has now"
        )
    verify_arms(manifest, session.arms)
    records = []
    tags = []
    for label, tag in ab_schedule(index + 1)[index]:
        arm = session.arm(label)
        tags.append(tag)
        print(f"[speedrun] {kind} {tag} start {_now()}", flush=True)
        if kind == "server":
            records.append(run_server_arm(session, manifest, arm, tag, quiesce))
        else:
            records.append(run_bench_arm(session, manifest, arm, tag, quiesce))
        print(f"[speedrun] {kind} {tag} done {_now()}", flush=True)
    peaks = [round(r["loadavg"]["foreign_runnable_mean"], 1) for r in records]
    if any(_contended(r) for r in records):
        set_aside_contended(session.path / "raw", kind, tags)
        print(
            f"[speedrun] {kind} pair {index} CONTENDED foreign runnable threads "
            f"{peaks}",
            flush=True,
        )
        return CONTENDED_EXIT
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m model_lab.weights_lab.speedrun")
    sub = ap.add_subparsers(dest="cmd", required=True)
    init = sub.add_parser("init")
    init.add_argument("--session", type=Path, required=True)
    init.add_argument("--a", required=True, help="model[:drafter] manifest ids")
    init.add_argument("--b", required=True, help="model[:drafter] manifest ids")
    init.add_argument(
        "--profile", default="serve-262k", choices=sorted(SERVER_PROFILES)
    )
    init.add_argument("--server", type=Path, default=BUILD / "llama-server")
    init.add_argument("--bench", type=Path, default=BUILD / "llama-bench")
    init.add_argument("--port", type=int, default=DEFAULT_PORT)
    init.add_argument("--bench-reps", type=int, default=3)
    init.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    for name in ("pair", "bench-pair"):
        p = sub.add_parser(name)
        p.add_argument("--session", type=Path, required=True)
        p.add_argument("--index", type=int, required=True)
        p.add_argument("--no-quiesce", action="store_true")
    done = sub.add_parser("done")
    done.add_argument("--session", type=Path, required=True)
    done.add_argument("--kind", choices=("server", "bench"), required=True)
    done.add_argument("--index", type=int, required=True)
    quiet = sub.add_parser("quiet")
    quiet.add_argument("--timeout", type=float, default=3600)
    cases = sub.add_parser("cases")
    cases.add_argument("--port", type=int, required=True)
    cases.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.cmd == "init":
        arms = (Arm.parse("a", args.a), Arm.parse("b", args.b))
        init_session(
            args.session,
            args.profile,
            arms,
            args.server,
            args.bench,
            args.port,
            args.bench_reps,
            args.manifest,
        )
    elif args.cmd == "cases":
        check_port(args.port)
        run_cases(args.port, args.out)
    elif args.cmd == "done":
        return 0 if pair_done(Session.load(args.session), args.index, args.kind) else 1
    elif args.cmd == "quiet":
        wait_quiet(LOAD_MAX, args.timeout)
    else:
        session = Session.load(args.session)
        kind = "server" if args.cmd == "pair" else "bench"
        return run_pair(session, args.index, kind, not args.no_quiesce)
    return 0


if __name__ == "__main__":
    sys.exit(main())
