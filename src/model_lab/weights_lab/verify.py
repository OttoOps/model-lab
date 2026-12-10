from __future__ import annotations

import argparse
import contextlib
import fcntl
import glob
import json
import os
import re
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gguf import GGUFReader
from gguf.constants import GGMLQuantizationType

from model_lab.weights_lab import band, kquant
from model_lab.weights_lab.bytemap import build_bytemap
from model_lab.weights_lab.edits import ENTRY_RE, LOCK, BlockChange, Editor, set_sha256
from model_lab.weights_lab.gguf_io import _copy_id
from model_lab.weights_lab.hashing import (
    DEFAULT_CACHE,
    FileStamp,
    HashCache,
    sha256_file,
)
from model_lab.weights_lab.manifest import (
    DEFAULT_MANIFEST,
    FAILING,
    Model,
    load_manifest,
    verify_files,
)
from model_lab.weights_lab.prompts import BENCH2_CASES, Case
from model_lab.weights_lab.requant import SPLIT_RE
from model_lab.weights_lab.serve import (
    SERVER_PROFILES,
    ServerProfile,
    load_check_command,
    server_command,
)
from model_lab.weights_lab.speedrun import (
    BUILD,
    _binary_info,
    check_port,
    run_cases,
    serving,
)

SCHEMA_VERSION = 1
GENERATOR = "model_lab.weights_lab.verify"
CHECKS = "checks"
REPO = Path(__file__).resolve().parents[3]
WORK = Path.home() / ".cache/weights-lab/verify"
REFERENCE = REPO / "docs/weights-lab/speed/hcq8-aa"
NSYS = Path("/usr/local/cuda/bin/nsys")
LANE_NEED_MIB = 26000
LANE_REFUSED = 75
LOAD_TIMEOUT_S = 1800
NSYS_FINISH_S = 1800
LANE_STOP_S = 300
STALE_RC = 65
LANE_STARTED = "lane.started"
BUILD_LIBS = ("libllama", "libggml", "libmtmd")
CASE_SETS: dict[str, tuple[Case, ...]] = {
    "bench2": BENCH2_CASES,
    "kernels": BENCH2_CASES[:2],
}
INVALID_RE = re.compile(r"tensor '([^']+)' has invalid data")
VALIDATE_RE = re.compile(r"ggml_validate_row_data: (.+)")
UNUSED_RE = re.compile(r"model has unused tensor (\S+) .*-- ignoring")
GGML_TYPE_RE = re.compile(r"\(ggml_type\)(\d+)")
TYPE_NAME_RE = re.compile(
    r"(?:^|[_:])(i?q[1-8]_(?:k|[01]|xxs|xs|s|m|nl)|mxfp4|tq[12]_0)(?=$|[_<])", re.I
)
NOOP_TENSOR = "blk.0.ffn_gate_exps.weight"
SYSTEM_CONFIG = Path("/etc/llama.cpp/config.ini")
ENV_FILTER = ("LLAMA_", "GGML_", "LD_")

Entry = dict[str, Any]


class VerifyError(RuntimeError):
    pass


class CheckFailed(VerifyError):
    """The check ran and could not finish; it is recorded as failed."""


class StaleInput(VerifyError):
    """A file the check pinned changed before or while it was served."""


def _check_copy(fd: int, path: Path, entry: Entry) -> None:
    if [int(v) for v in _copy_id(fd)] != entry["working_copy"].get(path.name):
        raise VerifyError(f"{path} is not the working copy {entry['id']} was made in")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    check_port(port)
    return port


def entries(log_dir: Path) -> list[Entry]:
    found = []
    for d in log_dir.iterdir():
        m = d / "manifest.json"
        if ENTRY_RE.match(d.name) and d.is_dir() and not d.is_symlink() and m.exists():
            found.append(json.loads(m.read_text()))
    return sorted(found, key=lambda e: int(e["id"].split("-", 1)[0]))


def check_loader_files(load: Sequence[Path]) -> None:
    """The files llama.cpp opens are the ones given: --shard is split on commas
    and honors quotes, and the first file's numbered siblings load on their own
    unless a --shard of the same name stands in for them."""
    if bad := [str(p) for p in load[1:] if "," in str(p) or '"' in str(p)]:
        raise VerifyError(f"shard paths may not contain a comma or quote: {bad}")
    m = SPLIT_RE.match(load[0].name)
    found = (
        sorted(load[0].parent.glob(f"{glob.escape(m[1])}-[0-9]*-of-{m[3]}.gguf"))
        if m
        else []
    )
    given = {p.resolve() for p in load}
    named = {p.name for p in load[1:]}
    if stray := [
        str(p) for p in found if p.resolve() not in given and p.name not in named
    ]:
        raise VerifyError(
            f"llama.cpp would also load {stray}, which the check never hashed"
        )


def server_env(out: Path, extra: Mapping[str, str]) -> dict[str, str]:
    """The caller's environment without llama.cpp or ggml settings and with no
    config.ini, so nothing selects or downloads a model file but the command."""
    if SYSTEM_CONFIG.exists():
        raise VerifyError(f"{SYSTEM_CONFIG} would apply to the server")
    config = out / "xdg-config"
    config.mkdir(mode=0o700, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(ENV_FILTER)}
    return {**env, "XDG_CONFIG_HOME": str(config), **extra}


def stamps(paths: Sequence[Path]) -> dict[str, FileStamp]:
    try:
        return {str(p): FileStamp.of(p) for p in paths}
    except OSError as e:
        raise StaleInput(f"{e.filename} is gone: {e.strerror}") from e


def library_hashes(binary: Path, build: Sequence[Path] | None = None) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in (build or build_files(binary))[1:]}


def check_loaded(pid: int, binary: Path, build: Mapping[str, FileStamp]) -> list[str]:
    """The libraries the server mapped. Each llama.cpp or ggml one must be a
    file of the build snapshot the record hashes, by directory and inode."""
    ours = {(str(Path(k).resolve().parent), st.inode) for k, st in build.items()}
    loaded: dict[str, int] = {}
    for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and ".so" in fields[5]:
            loaded[fields[5]] = int(fields[4])
    if stray := [
        lib
        for lib, inode in sorted(loaded.items())
        if Path(lib).name.startswith(BUILD_LIBS)
        and (str(Path(lib).parent), inode) not in ours
    ]:
        raise StaleInput(f"the server loaded {stray}, not the build's own libraries")
    return sorted(loaded)


def server_cwd(out: Path) -> Path:
    """An empty working directory: the binary's RUNPATH and ggml's backend
    search both look in it."""
    cwd = out / "cwd"
    cwd.mkdir(mode=0o700, exist_ok=True)
    if any(cwd.iterdir()):
        raise VerifyError(f"{cwd} is not empty")
    return cwd


def build_files(binary: Path) -> list[Path]:
    """The server and the shared libraries beside it that it loads."""
    return [binary, *sorted(binary.parent.glob("*.so*"))]


@dataclass(frozen=True)
class Target:
    """The head entry of an edit log and the files that serve it: the working
    copy at that entry's hashes and the extra files the entry was priced with."""

    log_dir: Path
    entry: Entry
    files: tuple[Path, ...]
    extra: tuple[Path, ...]
    sha256: Mapping[str, str]
    root: Mapping[str, str]
    stamped: Mapping[str, FileStamp] = field(default_factory=dict)

    @property
    def model(self) -> Model:
        return Model(
            id=f"edit:{self.entry['id']}",
            description=f"{self.log_dir} at {self.entry['id']}",
            files=(),
            load=(*self.files, *self.extra),
        )

    def stamps(self) -> dict[str, FileStamp]:
        return {str(p): FileStamp.of(p) for p in (*self.files, *self.extra)}

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.entry["id"],
            "kind": self.entry["kind"],
            "sha256": self.entry["sha256"],
            "files": [
                {
                    "name": p.name,
                    "path": str(p.resolve()),
                    "sha256": self.sha256[p.name],
                }
                for p in self.files
            ],
            "extra": [
                {"path": str(p.resolve()), "sha256": self.sha256[str(p.resolve())]}
                for p in self.extra
            ],
        }


def resolve(
    log_dir: Path,
    copy: Sequence[Path],
    entry_id: str | None = None,
    manifest_path: Path = DEFAULT_MANIFEST,
    hash_cache: Path | None = None,
) -> Target:
    if any(d.name.endswith(".pending") for d in log_dir.iterdir()):
        raise VerifyError(f"{log_dir} has a change in flight; run Editor.recover()")
    log = entries(log_dir)
    if not log:
        raise VerifyError(f"{log_dir} holds no edits")
    head = log[-1]
    if entry_id is not None and entry_id != head["id"]:
        raise VerifyError(
            f"{entry_id} is not the head of {log_dir} ({head['id']}); a check runs "
            "on the copy as it is now"
        )
    if "extra" not in head:
        raise VerifyError(f"{head['id']} predates manifest schema 2 and has no extra")
    files = tuple(Path(p) for p in copy)
    names = [p.name for p in files]
    if sorted(names) != sorted(f["name"] for f in head["files"]):
        raise VerifyError(
            f"{head['id']} covers {[f['name'] for f in head['files']]}, not {names}"
        )
    for p in files:
        fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            _check_copy(fd, p, head)
        finally:
            os.close(fd)
    extra = tuple(Path(e["path"]) for e in head["extra"])
    check_loader_files([*files, *extra])
    stamped = stamps([*files, *extra])
    cache = HashCache(hash_cache or DEFAULT_CACHE)
    sha = {p.name: cache.sha256(p) for p in files}
    if set_sha256(sha) != head["sha256"]:
        raise VerifyError(f"the working copy does not hash to {head['id']}")
    pins = {
        str(f.path.resolve()): f.sha256
        for f in load_manifest(manifest_path).all_files()
    }
    for e in log:
        for side in ("from", "to"):
            f = e.get("site", {}).get(side)
            if isinstance(f, dict) and "sha256" in f:
                pins[f["path"]] = f["sha256"]
    for p in extra:
        key = str(p.resolve())
        if not pins.get(key):
            raise VerifyError(f"{p} has no pin in the manifest or the edit log")
        sha[key] = cache.sha256(p)
        if pins[key] != sha[key]:
            raise VerifyError(f"{p} does not match its pin")
    if stamps([*files, *extra]) != stamped:
        raise VerifyError("the files changed while they were hashed")
    root = {f["name"]: f["parent_sha256"] for f in log[0]["files"]}
    return Target(log_dir, head, files, extra, sha, root, stamped)


@contextlib.contextmanager
def held(log_dir: Path, copy: Sequence[Path]) -> Iterator[None]:
    """Shared locks on the log and the working copy, taken before the head is
    resolved and kept until its last check is recorded, which an editor's
    exclusive locks exclude both ways."""
    fds: list[int] = []
    try:
        for path in (log_dir / LOCK, *copy):
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            except FileNotFoundError:
                raise VerifyError(f"no {path}") from None
            fds.append(fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise VerifyError(f"an editor holds {path}") from None
        yield
    finally:
        for fd in fds:
            os.close(fd)


def record(
    target: Target,
    check: str,
    passed: bool,
    result: Mapping[str, Any],
    *,
    started: str,
    binary: Path,
    out: Path,
    libraries: Mapping[str, str] | None = None,
) -> Path:
    """Write the check's result into the entry, as checks/NNNN-<check>.json."""
    entry_dir = target.log_dir / str(target.entry["id"])
    if entry_dir.is_symlink() or not entry_dir.is_dir():
        raise VerifyError(f"{entry_dir} is not the entry directory")
    checks = entry_dir / CHECKS
    checks.mkdir(mode=0o700, exist_ok=True)
    if checks.is_symlink():
        raise VerifyError(f"{checks} is a symlink")
    body = {
        "schema_version": SCHEMA_VERSION,
        "generator": GENERATOR,
        "check": check,
        "passed": passed,
        "started": started,
        "finished": _now(),
        "entry": target.as_dict(),
        "binary": {
            **_binary_info(binary),
            "libraries": dict(
                libraries if libraries is not None else library_hashes(binary)
            ),
        },
        "out": str(out),
        "result": dict(result),
    }
    fd, tmp = tempfile.mkstemp(dir=checks, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(body, indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())
        while True:
            seq = 1 + max(
                (int(p.name.split("-", 1)[0]) for p in checks.glob("[0-9]*-*.json")),
                default=0,
            )
            path = checks / f"{seq:04d}-{check}.json"
            try:
                os.link(tmp, path)
            except FileExistsError:
                continue
            return path
    finally:
        os.unlink(tmp)


def recorded(log_dir: Path, entry_id: str) -> list[dict[str, Any]]:
    checks = log_dir / entry_id / CHECKS
    if not checks.is_dir():
        return []
    return [json.loads(p.read_text()) for p in sorted(checks.glob("[0-9]*-*.json"))]


def _out(target: Target, check: str, out: Path | None) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    path = out or WORK / str(target.entry["sha256"])[:16] / f"{check}-{stamp}"
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    return path


def edited_tensors(log_dir: Path) -> set[str]:
    """Every tensor an entry of the log wrote or retyped."""
    names: set[str] = set()
    for e in entries(log_dir):
        site = e.get("site", {})
        names |= {r["tensor"] for r in e.get("regions", [])}
        names |= {t["tensor"] for t in site.get("tensors", [])}
        if "tensor" in site:
            names.add(site["tensor"])
    return names


def check_load(
    target: Target,
    binary: Path,
    out: Path,
    timeout_s: float = LOAD_TIMEOUT_S,
    build: Mapping[str, FileStamp] | None = None,
) -> tuple[bool, dict[str, Any]]:
    port = free_port()
    alias = f"wl-load-{os.getpid()}"
    cmd = load_check_command(binary, target.model, port, alias)
    env = server_env(out, {"CUDA_VISIBLE_DEVICES": ""})
    log = out / "load.log"
    error = None
    load_s = None
    loaded: list[str] = []
    with serving(cmd, env, port, alias, log, timeout_s, server_cwd(out)) as server:
        try:
            load_s = server.start()
        except RuntimeError as e:
            error = str(e)
        else:
            assert server.proc is not None
            loaded = check_loaded(
                server.proc.pid, binary, build or stamps(build_files(binary))
            )
    text = log.read_text(errors="replace")
    invalid = INVALID_RE.findall(text)
    findings = VALIDATE_RE.findall(text)
    unused = UNUSED_RE.findall(text)
    unvalidated = sorted(edited_tensors(target.log_dir) & set(unused))
    passed = error is None and not invalid and not findings and not unvalidated
    return passed, {
        "command": cmd,
        "env": {"CUDA_VISIBLE_DEVICES": ""},
        "load_s": load_s,
        "error": error,
        "invalid_tensors": invalid,
        "findings": findings,
        "unused_tensors": unused,
        "unvalidated_edits": unvalidated,
        "loaded_libraries": loaded,
        "log": str(log),
    }


def _session_command(
    meta: Mapping[str, Any],
    run: Mapping[str, Any],
    drafted: set[str],
    profile: ServerProfile,
) -> list[str]:
    """The command serve.py builds for the session's pinned files, at the run's
    own port and alias."""
    paths = [Path(p) for p, _ in meta["pins"][0]]
    model = Model("m", "", (), tuple(p for p in paths if p.name not in drafted))
    drafts = tuple(p for p in paths if p.name in drafted)
    drafter = Model("d", "", (), drafts) if drafts else None
    cmd = run["command"]
    if not isinstance(cmd, list) or not all(isinstance(a, str) for a in cmd):
        raise TypeError("the command is not a list of strings")
    port = int(cmd[cmd.index("--port") + 1]) if "--port" in cmd else 0
    alias = cmd[cmd.index("--alias") + 1] if "--alias" in cmd else ""
    binary = Path(meta["binaries"]["llama-server"]["path"])
    return server_command(binary, profile, model, drafter, port, alias)


def reference(
    session: Path,
    binary_sha256: str,
    target: Target,
    cases: Sequence[Case],
    manifest_path: Path = DEFAULT_MANIFEST,
) -> dict[str, Any]:
    """The content hashes stock gave in a speed session, which must agree across
    every clean run, and the session's drafter and profile, which a check reuses.
    The session must have run this binary on the stock files the log started from."""
    meta = json.loads((session / "session.json").read_text())
    if meta["binaries"]["llama-server"]["sha256"] != binary_sha256:
        raise VerifyError(f"{session} ran another llama-server build")
    arm = meta["arms"][0]
    if any(
        (a["model"], a["drafter"]) != (arm["model"], arm["drafter"])
        for a in meta["arms"]
    ):
        raise VerifyError(f"{session} is not a stock-vs-stock session")
    profile = SERVER_PROFILES.get(meta["profile"]["name"])
    if profile is None or json.loads(json.dumps(profile.as_dict())) != meta["profile"]:
        raise VerifyError(f"{session} ran another {meta['profile']['name']} profile")
    if any(p != meta["pins"][0] for p in meta["pins"]):
        raise VerifyError(f"{session} ran different files across its runs")
    pinned = {Path(p).name: sha for p, sha in meta["pins"][0]}
    for name, sha in target.root.items():
        if pinned.get(name) != sha:
            raise VerifyError(f"{session} did not run the stock {name} this log edits")
    drafted: set[str] = set()
    if arm["drafter"]:
        for f in load_manifest(manifest_path).model(arm["drafter"]).load_files():
            if pinned.get(f.path.name) != f.sha256:
                raise VerifyError(f"{session} ran another {f.path.name}")
            drafted.add(f.path.name)
    extra_as_run = {
        p.name: pinned.get(p.name) == target.sha256[str(p.resolve())]
        for p in target.extra
    }
    servers, _ = band.load_records(session)
    if not servers:
        raise VerifyError(f"{session} has no server runs")
    names = {c.name for c in cases}
    for r in servers:
        run = f"{session} run {r.get('tag')}"
        if (r["arm"]["model"], r["arm"]["drafter"]) != (arm["model"], arm["drafter"]):
            raise VerifyError(f"{run} served another arm")
        try:
            expected = _session_command(meta, r, drafted, profile)
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise VerifyError(f"{run} has a malformed command: {e!r}") from e
        if r["command"] != expected:
            raise VerifyError(f"{run} ran another command than the session pins")
        if r["env"] != profile.env:
            raise VerifyError(f"{run} ran with another environment")
        if lacking := names - {c["case"] for c in r["cases"]}:
            raise VerifyError(f"{run} has no {sorted(lacking)}")
    hashes: dict[str, str] = {}
    for case in cases:
        seen = {
            c["timings"]["content_hash"]
            for r in servers
            for c in r["cases"]
            if c["case"] == case.name
        }
        if len(seen) != 1:
            raise VerifyError(f"{session} has {sorted(seen)} for {case.name}")
        hashes[case.name] = seen.pop()
    return {
        "session": str(session),
        "model": arm["model"],
        "drafter": arm["drafter"],
        "profile": meta["profile"]["name"],
        "runs": len(servers),
        "server_sha256": binary_sha256,
        "extra_as_run": extra_as_run,
        "hashes": hashes,
    }


def _descendants(pid: int) -> list[int]:
    out = []
    todo = [pid]
    while todo:
        p = todo.pop()
        for task in Path(f"/proc/{p}/task").glob("*"):
            try:
                kids = [int(k) for k in (task / "children").read_text().split()]
            except OSError:
                continue
            out += kids
            todo += kids
    return out


def _target_pid(nsys_pid: int, binary: Path) -> int:
    want = binary.resolve()
    for pid in _descendants(nsys_pid):
        try:
            exe = Path(os.readlink(f"/proc/{pid}/exe"))
        except OSError:
            continue
        if exe == want:
            return pid
    raise VerifyError(f"no {binary.name} under nsys pid {nsys_pid}")


def _stop_target(nsys_pid: int, binary: Path) -> int:
    """Stop the profiled llama-server, not nsys, so nsys finishes its report."""
    pid = _target_pid(nsys_pid, binary)
    os.kill(pid, 15)
    return pid


def serve_job(job_path: Path) -> None:
    """The GPU part of a check, run inside the lane: serve the target with the
    job's profile and drafter, send its cases, and with nsys profile the run."""
    job = json.loads(job_path.read_text())
    (job_path.parent / LANE_STARTED).touch()
    pinned = {k: FileStamp(**v) for k, v in job.get("stamps", {}).items()}
    if stamps([Path(k) for k in pinned]) != pinned:
        raise StaleInput("a pinned file changed before the lane started")
    out = Path(job["out"])
    binary = Path(job["binary"])
    profile = SERVER_PROFILES[job["profile"]]
    model = Model("target", "", (), tuple(Path(p) for p in job["load"]))
    drafter = (
        Model("drafter", "", (), tuple(Path(p) for p in job["drafter_load"]))
        if job["drafter_load"]
        else None
    )
    port = free_port()
    alias = f"wl-verify-{os.getpid()}"
    cmd = server_command(binary, profile, model, drafter, port, alias)
    rep = out / "profile"
    if job["nsys"]:
        cmd = [
            str(NSYS),
            "profile",
            "--trace=cuda,osrt",
            "--cuda-graph-trace=node",
            f"--output={rep}",
            "--force-overwrite=true",
            *cmd,
        ]
    env = server_env(out, profile.env)
    with serving(
        cmd, env, port, alias, out / "server.log", cwd=server_cwd(out)
    ) as server:
        load_s = server.start()
        assert server.proc is not None
        pid = _target_pid(server.proc.pid, binary) if job["nsys"] else server.proc.pid
        here = str(binary.parent)
        build = {k: v for k, v in pinned.items() if str(Path(k).parent) == here}
        loaded = check_loaded(pid, binary, build or stamps(build_files(binary)))
        (out / "loaded.json").write_text(json.dumps(loaded) + "\n")
        run_cases(port, out / "cases.json", CASE_SETS[job["cases"]])
        if job["nsys"]:
            assert server.proc is not None
            _stop_target(server.proc.pid, binary)
            server.proc.wait(timeout=NSYS_FINISH_S)
    if job["nsys"]:
        subprocess.run(
            [
                str(NSYS),
                "export",
                "--type=sqlite",
                f"--output={rep}.sqlite",
                "--force-overwrite=true",
                f"{rep}.nsys-rep",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    (out / "serve.json").write_text(
        json.dumps(
            {"command": cmd, "port": port, "load_s": load_s, "loaded": loaded},
            indent=2,
        )
        + "\n"
    )


def stop_lane_job(proc: subprocess.Popen[bytes], started: Path) -> None:
    """A job still queued is killed with its flock, since gpu-policy's wait
    survives SIGTERM; a job the lane started, which marks started first, gets
    SIGTERM to stop its server."""
    if proc.poll() is not None:
        return
    if not started.exists():
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        return
    proc.terminate()
    try:
        proc.wait(timeout=LANE_STOP_S)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def _run_lane_job(job: Mapping[str, Any], lane: bool, need_mib: int) -> None:
    """Run the job in this process, or in a child inside its own lane hold."""
    out = Path(job["out"]).absolute()
    job_path = out / "job.json"
    job_path.write_text(json.dumps(job, indent=2) + "\n")
    if not lane:
        try:
            serve_job(job_path)
        except StaleInput:
            raise
        except Exception as e:
            raise CheckFailed(f"the served run failed: {e}") from e
        return
    gp = shutil.which("gpu-policy") or "gpu-policy"
    cmd = [
        gp,
        "run",
        "--need",
        str(need_mib),
        "--wait",
        "--",
        sys.executable,
        "-m",
        "model_lab.weights_lab.verify",
        "serve",
        "--job",
        str(job_path),
    ]
    proc = subprocess.Popen(cmd, cwd=REPO, start_new_session=True)
    try:
        rc = proc.wait()
    except BaseException:
        stop_lane_job(proc, out / LANE_STARTED)
        raise
    if rc == STALE_RC:
        raise StaleInput(f"a served file changed while the job was queued; see {out}")
    if rc == LANE_REFUSED:
        raise VerifyError("the GPU lane refused the job")
    if rc != 0:
        raise CheckFailed(f"the served run exited {rc}; see {out / 'server.log'}")


def _served(
    target: Target,
    binary: Path,
    ref: Mapping[str, Any],
    out: Path,
    *,
    cases: str,
    nsys: bool,
    lane: bool,
    need_mib: int,
    manifest_path: Path,
) -> tuple[dict[str, Any], list[str]]:
    manifest = load_manifest(manifest_path)
    drafter = manifest.model(ref["drafter"]) if ref["drafter"] else None
    pinned = dict(target.stamped)
    drafter_types: list[str] = []
    if drafter is not None:
        drafted = stamps(drafter.load)
        bad = [
            c
            for c in verify_files(
                manifest, HashCache(DEFAULT_CACHE), drafter.load_files()
            )
            if c.status in FAILING
        ]
        if bad:
            raise VerifyError(f"drafter {drafter.id}: {bad[0].status} {bad[0].detail}")
        check_loader_files(drafter.load)
        try:
            drafter_types = tensor_types(drafter.load)
        except OSError as e:
            raise StaleInput(f"drafter {drafter.id} changed: {e}") from e
        if stamps(drafter.load) != drafted:
            raise VerifyError(f"drafter {drafter.id} changed while it was hashed")
        pinned |= drafted
    pinned |= stamps(build_files(binary))
    job = {
        "out": str(out.absolute()),
        "binary": str(binary.absolute()),
        "profile": ref["profile"],
        "load": [str(p.absolute()) for p in target.model.load],
        "drafter_load": [str(p.absolute()) for p in drafter.load] if drafter else [],
        "cases": cases,
        "nsys": nsys,
        "stamps": {k: asdict(v) for k, v in pinned.items()},
    }
    _run_lane_job(job, lane, need_mib)
    if stamps([Path(k) for k in pinned]) != pinned:
        raise StaleInput("a served file changed while the check ran")
    ran = json.loads((out / "cases.json").read_text())
    got = {c["case"]: c["timings"]["content_hash"] for c in ran["cases"]}
    expected = {k: v for k, v in ref["hashes"].items() if k in got}
    mismatched = [k for k in expected if got[k] != expected[k]]
    served = json.loads((out / "serve.json").read_text())
    return {
        "command": served["command"],
        "load_s": served["load_s"],
        "loaded_libraries": served.get("loaded", []),
        "drafter_types": drafter_types,
        "reference": dict(ref),
        "hashes": got,
        "expected": expected,
        "mismatched": mismatched,
        "cases": ran["cases"],
    }, mismatched


def check_hashes(
    target: Target,
    binary: Path,
    out: Path,
    *,
    session: Path = REFERENCE,
    lane: bool = True,
    need_mib: int = LANE_NEED_MIB,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> tuple[bool, dict[str, Any]]:
    cases = CASE_SETS["bench2"]
    ref = reference(session, sha256_file(binary), target, cases, manifest_path)
    result, mismatched = _served(
        target,
        binary,
        ref,
        out,
        cases="bench2",
        nsys=False,
        lane=lane,
        need_mib=need_mib,
        manifest_path=manifest_path,
    )
    return not mismatched and len(result["hashes"]) == len(cases), result


def _type_name(n: int) -> str:
    try:
        return GGMLQuantizationType(n).name
    except ValueError:
        return str(n)


def kernel_key(name: str) -> str:
    """A demangled kernel name without its parameter list, template arguments kept."""
    depth = 0
    for i, ch in enumerate(name):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth == 0 and i > 0:
            return name[:i].removeprefix("void ").strip()
    return name.removeprefix("void ").strip()


def kernel_types(name: str) -> list[str]:
    """The ggml types a kernel names, as template arguments or in its own name."""
    types = {_type_name(int(t)) for t in GGML_TYPE_RE.findall(name)}
    for m in TYPE_NAME_RE.findall(kernel_key(name)):
        with contextlib.suppress(KeyError):
            types.add(GGMLQuantizationType[m.upper()].name)
    return sorted(types)


def kernel_summary(sqlite_path: Path) -> dict[str, Any]:
    with contextlib.closing(
        sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    ) as db:
        rows = db.execute(
            "select s.value, count(*), sum(k.end - k.start) "
            "from CUPTI_ACTIVITY_KIND_KERNEL k "
            "join StringIds s on s.id = k.demangledName "
            "group by s.value"
        ).fetchall()
    kernels: dict[str, dict[str, Any]] = {}
    for name, count, ns in rows:
        key = kernel_key(str(name))
        k = kernels.setdefault(
            key,
            {
                "kernel": key,
                "types": kernel_types(str(name)),
                "count": 0,
                "total_us": 0.0,
            },
        )
        k["count"] += int(count)
        k["total_us"] += int(ns) / 1e3
    by_type: dict[str, dict[str, Any]] = {}
    for k in kernels.values():
        for t in k["types"]:
            b = by_type.setdefault(t, {"count": 0, "total_us": 0.0, "kernels": []})
            b["count"] += k["count"]
            b["total_us"] += k["total_us"]
            b["kernels"].append(k["kernel"])
    ordered = sorted(kernels.values(), key=lambda k: -k["total_us"])
    return {
        "kernels": [{**k, "total_us": round(k["total_us"], 1)} for k in ordered],
        "by_type": {
            t: {
                **b,
                "total_us": round(b["total_us"], 1),
                "kernels": sorted(b["kernels"]),
            }
            for t, b in sorted(by_type.items())
        },
    }


def kernel_diff(cand: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, Any]:
    c = {k["kernel"]: k for k in cand["kernels"]}
    b = {k["kernel"]: k for k in base["kernels"]}
    types = sorted(set(cand["by_type"]) | set(base["by_type"]))
    return {
        "only_candidate": sorted(set(c) - set(b)),
        "only_baseline": sorted(set(b) - set(c)),
        "by_type": {
            t: {
                "baseline_count": base["by_type"].get(t, {}).get("count", 0),
                "candidate_count": cand["by_type"].get(t, {}).get("count", 0),
                "baseline_us": base["by_type"].get(t, {}).get("total_us", 0.0),
                "candidate_us": cand["by_type"].get(t, {}).get("total_us", 0.0),
            }
            for t in types
        },
    }


def type_changes(log_dir: Path, entry: Entry) -> list[dict[str, str]]:
    """The tensors whose type the entry changes: a graft or requant to another
    type, an engram swap to a table of another type, or the revert of either."""
    if entry["kind"] == "revert":
        undone = next(e for e in entries(log_dir) if e["id"] == entry["reverts"])
        return [
            {"tensor": c["tensor"], "from": c["to"], "to": c["from"]}
            for c in type_changes(log_dir, undone)
        ]
    site = entry.get("site", {})
    out = [
        {"tensor": t["tensor"], "from": t["type"], "to": t["new_type"]}
        for t in site.get("tensors", [])
        if t["type"] != t["new_type"]
    ]
    if "from" in site and "to" in site and site["from"]["type"] != site["to"]["type"]:
        out.append(
            {
                "tensor": site["tensor"],
                "from": site["from"]["type"],
                "to": site["to"]["type"],
            }
        )
    return out


def placements(
    target: Target, profile: str, edited: set[str]
) -> tuple[dict[str, str], set[str]]:
    """Where each edited tensor sits under the profile, and the types of the
    GPU tensors the log did not edit."""
    bm = build_bytemap(
        [*target.files, *target.extra], SERVER_PROFILES[profile].placement
    )
    placed: dict[str, str] = {
        r.name: r.placement for r in bm.tensors if r.name in edited
    }
    others = {
        r.ggml_type for r in bm.tensors if r.placement == "GPU" and r.name not in edited
    }
    return placed, others


def tensor_types(paths: Sequence[Path]) -> list[str]:
    return sorted(
        {
            GGMLQuantizationType(int(t.tensor_type)).name
            for p in paths
            for t in GGUFReader(p).tensors
        }
    )


def attribution(
    placement: str,
    to: str,
    seen: set[str],
    base_types: set[str] | None,
    others: set[str],
) -> str:
    """How far the profile can tie the new type's kernels to the edited tensor."""
    if placement != "GPU":
        return f"none: the tensor is {placement}, so no CUDA kernel reads it"
    if to not in seen:
        return "none: no profiled kernel names this type"
    if to in others:
        return "shared: unedited GPU tensors are of this type too"
    if base_types is None:
        return "unknown: no baseline profile to compare"
    if to in base_types:
        return "shared: the baseline ran kernels of this type"
    return "direct: only edited tensors are of this type, and only this run names it"


def check_kernels(
    target: Target,
    binary: Path,
    out: Path,
    *,
    baseline: Path | None = None,
    session: Path = REFERENCE,
    lane: bool = True,
    need_mib: int = LANE_NEED_MIB,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> tuple[bool, dict[str, Any]]:
    cases = CASE_SETS["kernels"]
    base = None
    if baseline is not None:
        base = json.loads(baseline.read_text())
        if base.get("check") != "kernels" or not base.get("passed"):
            raise VerifyError(f"{baseline} is not a passed kernels check")
        if not {"reference", "summary"} <= set(base["result"]):
            raise VerifyError(f"{baseline} has no reference or summary")
    ref = reference(session, sha256_file(binary), target, cases, manifest_path)
    if base is not None:
        was = base["result"]["reference"]
        if (
            base["binary"]["sha256"] != ref["server_sha256"]
            or base["binary"].get("libraries") != library_hashes(binary)
            or (was["session"], was["profile"], was["drafter"])
            != (ref["session"], ref["profile"], ref["drafter"])
        ):
            raise VerifyError(
                f"{baseline} ran another server build, profile, session or drafter"
            )
    result, mismatched = _served(
        target,
        binary,
        ref,
        out,
        cases="kernels",
        nsys=True,
        lane=lane,
        need_mib=need_mib,
        manifest_path=manifest_path,
    )
    sqlite_path = out / "profile.sqlite"
    try:
        summary = kernel_summary(sqlite_path)
    except sqlite3.Error as e:
        raise CheckFailed(f"cannot read the profile {sqlite_path}: {e}") from e
    changes = type_changes(target.log_dir, target.entry)
    landed = {c["to"]: summary["by_type"].get(c["to"]) for c in changes}
    placed, others = placements(target, ref["profile"], edited_tensors(target.log_dir))
    others |= set(result["drafter_types"])
    base_types = set(base["result"]["summary"]["by_type"]) if base else None
    for c in changes:
        c["placement"] = placed.get(c["tensor"], "absent")
        c["attribution"] = attribution(
            c["placement"], c["to"], set(summary["by_type"]), base_types, others
        )
    result |= {
        "type_changes": changes,
        "conclusive": bool(changes)
        and all(c["attribution"].startswith("direct") for c in changes),
        "new_type_kernels": landed,
        "profile": {
            "nsys_rep": str(out / "profile.nsys-rep"),
            "sqlite": str(sqlite_path),
            "sqlite_sha256": sha256_file(sqlite_path),
        },
        "summary": summary,
    }
    if baseline is not None and base is not None:
        result["baseline"] = {
            "record": str(baseline),
            "entry": base["entry"]["id"],
            "entry_sha256": base["entry"]["sha256"],
        }
        result["diff"] = kernel_diff(summary, base["result"]["summary"])
    return bool(summary["kernels"]), result


def make_noop(
    work_dir: Path,
    log_dir: Path,
    model_id: str = "q4_k_s-hcq8",
    tensor: str = NOOP_TENSOR,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> dict[str, Any]:
    """A working copy of a manifest model with one edit that writes nothing: block
    0 of tensor gets its own d back, through the editor's full journal and commit."""
    model = load_manifest(manifest_path).model(model_id)
    main = [f.path for f in model.load_files() if f.role == "shard"]
    extra = [f.path for f in model.load_files() if f.role != "shard"]
    ed = Editor.working_copy(main, work_dir, log_dir, extra=extra)
    try:
        t = ed.shards.tensor(tensor)
        raw = ed.shards.read_blocks(tensor, 0, 1)
        d = float(kquant.unpack(raw, t.qtype).d[0])
        entry = ed.block(tensor, [BlockChange(0, d=d)])
        copy = [str(p) for p in ed.shards.paths]
    finally:
        ed.close()
    return {"copy": copy, "log_dir": str(log_dir), "entry": entry["id"]}


def _summary_line(check: str, passed: bool, result: Mapping[str, Any]) -> str:
    verdict = "PASS" if passed else "FAIL"
    if check != "load" and "error" in result:
        extra = f"error={result['error']}"
    elif check == "load":
        extra = f"load_s={result['load_s']} invalid={result['invalid_tensors']}"
    elif check == "hashes":
        extra = " ".join(f"{k}={v}" for k, v in result["hashes"].items())
    else:
        seen = [c["attribution"].split(":")[0] for c in result["type_changes"]]
        extra = f"conclusive={result['conclusive']} attribution={seen}"
    return f"{check}: {verdict} {extra}"


def _run_one(
    check: str,
    target: Target,
    binary: Path,
    where: Path,
    *,
    build: Mapping[str, FileStamp],
    lane: bool,
    need_mib: int,
    session: Path,
    baseline: Path | None,
    manifest_path: Path,
) -> tuple[bool, dict[str, Any]]:
    if check == "load":
        return check_load(target, binary, where, build=build)
    if check == "hashes":
        return check_hashes(
            target,
            binary,
            where,
            session=session,
            lane=lane,
            need_mib=need_mib,
            manifest_path=manifest_path,
        )
    return check_kernels(
        target,
        binary,
        where,
        baseline=baseline,
        session=session,
        lane=lane,
        need_mib=need_mib,
        manifest_path=manifest_path,
    )


def run_checks(
    checks: Sequence[str],
    log_dir: Path,
    copy: Sequence[Path],
    *,
    entry_id: str | None,
    binary: Path,
    out: Path | None,
    lane: bool,
    need_mib: int,
    session: Path,
    baseline: Path | None,
    manifest_path: Path,
    kernels_if_retyped: bool = False,
) -> bool:
    """Lock the log and copy, resolve the head, and run and record each check
    under the same locks; a check that fails to finish is recorded as failed."""
    ok = True
    with held(log_dir, copy):
        target = resolve(log_dir, copy, entry_id, manifest_path)
        checks = list(checks)
        if kernels_if_retyped and type_changes(log_dir, target.entry):
            checks.append("kernels")
        build = build_files(binary)
        before = {**target.stamped, **stamps(build)}
        libraries = library_hashes(binary, build)
        for check in checks:
            started = _now()
            where = _out(target, check, out / check if out and len(checks) > 1 else out)
            try:
                passed, result = _run_one(
                    check,
                    target,
                    binary,
                    where,
                    build={str(p): before[str(p)] for p in build},
                    lane=lane,
                    need_mib=need_mib,
                    session=session,
                    baseline=baseline,
                    manifest_path=manifest_path,
                )
            except CheckFailed as e:
                passed, result = False, {"error": str(e)}
                if (where / "loaded.json").exists():
                    loaded = json.loads((where / "loaded.json").read_text())
                    result["loaded_libraries"] = loaded
            if (
                build_files(binary) != build
                or stamps([Path(k) for k in before]) != before
            ):
                raise VerifyError("the files changed while the check ran")
            path = record(
                target,
                check,
                passed,
                result,
                started=started,
                binary=binary,
                out=where,
                libraries=libraries,
            )
            print(f"{_summary_line(check, passed, result)} -> {path}", flush=True)
            ok = passed and ok
    return ok


def _absolute(value: Any) -> Any:
    if isinstance(value, Path):
        return value.absolute()
    if isinstance(value, list):
        return [_absolute(v) for v in value]
    return value


def _on_term(signum: int, frame: object) -> None:
    sys.exit(128 + signum)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m model_lab.weights_lab.verify")
    sub = ap.add_subparsers(dest="cmd", required=True)
    noop = sub.add_parser("noop", help="make a working copy with a no-op edit")
    noop.add_argument("--work-dir", type=Path, required=True)
    noop.add_argument("--log-dir", type=Path, required=True)
    noop.add_argument("--model", default="q4_k_s-hcq8")
    noop.add_argument("--tensor", default=NOOP_TENSOR)
    for name in ("load", "hashes", "kernels", "all"):
        p = sub.add_parser(name)
        p.add_argument("--log-dir", type=Path, required=True)
        p.add_argument("--copy", type=Path, nargs="+", required=True)
        p.add_argument("--entry")
        p.add_argument("--server", type=Path, default=BUILD / "llama-server")
        p.add_argument("--out", type=Path)
        p.add_argument("--no-lane", action="store_true")
        p.add_argument("--need", type=int, default=LANE_NEED_MIB)
        p.add_argument("--reference", type=Path, default=REFERENCE)
        p.add_argument("--baseline", type=Path, help="a kernels check record")
    status = sub.add_parser("status")
    status.add_argument("--log-dir", type=Path, required=True)
    status.add_argument("--entry")
    serve = sub.add_parser("serve", help="the GPU part of a check, inside the lane")
    serve.add_argument("--job", type=Path, required=True)
    for p in sub.choices.values():
        p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = ap.parse_args(argv)
    for k, v in vars(args).items():
        setattr(args, k, _absolute(v))
    signal.signal(signal.SIGTERM, _on_term)

    if args.cmd == "serve":
        try:
            serve_job(args.job)
        except StaleInput as e:
            print(f"refused: {e}", file=sys.stderr)
            return STALE_RC
        return 0
    if args.cmd == "noop":
        print(
            json.dumps(
                make_noop(
                    args.work_dir, args.log_dir, args.model, args.tensor, args.manifest
                ),
                indent=2,
            )
        )
        return 0
    if args.cmd == "status":
        log = entries(args.log_dir)
        for ent in (
            log if args.entry is None else [x for x in log if x["id"] == args.entry]
        ):
            for r in recorded(args.log_dir, ent["id"]):
                verdict = "PASS" if r["passed"] else "FAIL"
                print(f"{ent['id']} {r['check']} {verdict} {r['finished']}")
        return 0
    try:
        ok = run_checks(
            ["load", "hashes"] if args.cmd == "all" else [args.cmd],
            args.log_dir,
            args.copy,
            entry_id=args.entry,
            binary=args.server,
            out=args.out,
            lane=not args.no_lane,
            need_mib=args.need,
            session=args.reference,
            baseline=args.baseline,
            manifest_path=args.manifest,
            kernels_if_retyped=args.cmd == "all",
        )
    except VerifyError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
