from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from model_lab.weights_lab.manifest import Manifest, manifest_from_text
from model_lab.weights_lab.serve import SERVER_PROFILES, server_command
from model_lab.weights_lab.speedrun import (
    BUILD,
    CANONICAL_LOG,
    Arm,
    _binary_info,
    _healthy,
    _serves,
    _tee,
    check_port,
    verify_arms,
)
from model_lab.weights_lab.tier1.env import (
    ENVS,
    IFBENCH,
    NLTK_DIR,
    HarnessEnv,
    nltk_data,
)
from model_lab.weights_lab.tier1.pins import (
    DATA,
    fetch,
    remote_dataset,
    verify_harnesses,
)
from model_lab.weights_lab.tier1.proxy import Policy, Proxy, Recorder, Upstream, serve
from model_lab.weights_lab.tier1.sampling import Sampling
from model_lab.weights_lab.tier1.stub import STUB_MODEL, STUB_MODEL_FILE
from model_lab.weights_lab.tier1.suites import SUITES, Selection, Suite, Tier

PROFILE = "serve-262k"
LANE_NEED_MIB = 26_000
PROMPT_WINDOW = 262_144
DATA_SEED = 20_261_210
HEALTH_TIMEOUT_S = 900
DRIVERS = Path(__file__).with_name("drivers")
DRIVER_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "HF_HUB_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "NLTK_DATA": str(NLTK_DIR),
}
GENERATED = "generated.ok"
SERVER_ENV = {"LLAMA_SERVER_SLOTS_DEBUG": "1"}
SERVER_ARGS = ("--ctx-checkpoints", "0")
SANDBOXED = frozenset({"lcb"})


class RunError(RuntimeError):
    pass


@dataclass(frozen=True)
class Plan:
    run_dir: str
    model: str
    drafter: str | None
    suites: tuple[str, ...]
    tier: Tier
    run_seed: int
    data_seed: int
    repeats: int
    port: int
    proxy_port: int
    upstream: str | None
    alias: str
    manifest: str
    manifest_sha256: str = ""

    @property
    def path(self) -> Path:
        return Path(self.run_dir)

    def as_json(self) -> dict[str, Any]:
        out: dict[str, Any] = json.loads(json.dumps(asdict(self)))
        return out

    def save(self) -> Path:
        self.path.mkdir(parents=True, exist_ok=True)
        dest = self.path / "plan.json"
        dest.write_text(json.dumps(self.as_json(), indent=2) + "\n")
        return dest

    @classmethod
    def load(cls, path: Path) -> Plan:
        raw = json.loads(path.read_text())
        raw["suites"] = tuple(raw["suites"])
        return cls(**raw)


@dataclass(frozen=True)
class Job:
    suite: Suite
    selection: Selection
    dir: Path

    @property
    def name(self) -> str:
        return f"{self.suite.id}/{self.selection.name}"

    @property
    def env(self) -> HarnessEnv:
        return ENVS["evalscope" if self.suite.harness == "evalscope" else "lmeval"]

    @property
    def work(self) -> Path:
        return self.dir / "work"

    @property
    def data(self) -> Path:
        return self.dir / "data"

    @property
    def ids(self) -> Path:
        return self.dir / "ids.json"

    @property
    def calls(self) -> Path:
        return self.dir / "calls.jsonl"

    @property
    def scores(self) -> Path:
        return self.dir / "scores.jsonl"


def jobs(plan: Plan) -> list[Job]:
    out = []
    for sid in plan.suites:
        suite = SUITES[sid]
        for sel in suite.selections(plan.tier):
            out.append(Job(suite, sel, plan.path / suite.id / sel.name))
    return out


def sampling_for(suite: Suite) -> Sampling:
    return Sampling(reasoning_effort=suite.effort)


def sources(manifest: Manifest, suite: Suite) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for ds_id in suite.datasets:
        out[ds_id] = [str(p) for p in fetch(remote_dataset(manifest, ds_id)).values()]
    if suite.grader == "ifbench":
        out["ifbench-upstream"] = [str(IFBENCH.ensure() / "data/IFBench_test.jsonl")]
    return out


def _named(paths: Sequence[str], suffix: str) -> str:
    found = [p for p in paths if p.endswith(suffix)]
    if len(found) != 1:
        raise RunError(f"expected one source ending {suffix!r}, found {found}")
    return found[0]


def generation_config(sampling: Sampling) -> dict[str, Any]:
    body = sampling.body()
    return {
        "temperature": body["temperature"],
        "top_p": body["top_p"],
        "top_k": body["top_k"],
        "presence_penalty": body["presence_penalty"],
        "max_tokens": body["max_tokens"],
        "timeout": 21_600,
        "extra_body": {k: v for k, v in body.items() if k != "temperature"},
    }


def evalscope_spec(
    plan: Plan, job: Job, srcs: Mapping[str, list[str]], api_url: str
) -> dict[str, Any]:
    suite, sel = job.suite, job.selection
    dataset_args: dict[str, Any] = {"subset_list": ["default"], **suite.dataset_args}
    if suite.datasets:
        dataset_args["dataset_id"] = str(job.data)
    if sel.subsets:
        dataset_args["subset_list"] = list(sel.subsets)
    spec: dict[str, Any] = {
        "suite": suite.id,
        "benchmark": suite.benchmark,
        "selection": {
            "name": sel.name,
            "limit": sel.limit,
            "ids": list(sel.ids) if sel.ids is not None else None,
            "params": dict(sel.params),
        },
        "primary": suite.datasets[0] if suite.datasets else None,
        "sources": dict(srcs),
        "data_dir": str(job.data) if suite.datasets else None,
        "ids_path": str(job.ids),
        "prompt_window": PROMPT_WINDOW,
        "model": plan.alias,
        "api_url": api_url,
        "dataset_args": dataset_args,
        "generation_config": generation_config(sampling_for(suite)),
        "grade_workers": suite.grade_workers,
        "limit": sel.limit,
        "repeats": plan.repeats,
        "work_dir": str(job.work),
        "seed": plan.data_seed,
        "main_metric": suite.main_metric,
        "evalscope_version": dict(job.env.packages)["evalscope"],
    }
    if suite.grader == "ifbench":
        spec["ifbench_path"] = str(IFBENCH.path)
    return spec


def lmeval_spec(
    plan: Plan, job: Job, srcs: Mapping[str, list[str]], api_url: str
) -> dict[str, Any]:
    sel = job.selection
    ruler, tok = srcs["ruler-sources"], srcs["qwen4-tokenizer"]
    return {
        "suite": job.suite.id,
        "model": plan.alias,
        "api_url": f"{api_url}/chat/completions",
        "tasks": list(sel.subsets or ()),
        "length": int(sel.params["length"]),
        "limit": sel.limit,
        "samples": sel.limit or 500,
        "seed": plan.data_seed,
        "tokenizer": str(Path(_named(tok, "/tokenizer.json")).parent),
        "essays": _named(ruler, "/essays.parquet"),
        "squad": _named(ruler, "/dev-v2.0.json"),
        "hotpot": _named(ruler, "/hotpot_dev_distractor_v1.json"),
        "gen_kwargs": sampling_for(job.suite).body(),
        "work_dir": str(job.work),
        "lm_eval_version": dict(job.env.packages)["lm-eval"],
    }


def driver_spec(
    plan: Plan, job: Job, srcs: Mapping[str, list[str]], api_url: str
) -> dict[str, Any]:
    if job.suite.harness == "evalscope":
        return evalscope_spec(plan, job, srcs, api_url)
    return lmeval_spec(plan, job, srcs, api_url)


def run_driver(job: Job, phase: str, spec_path: Path | None = None) -> None:
    driver = DRIVERS / (
        "es_driver.py" if job.suite.harness == "evalscope" else "lme_driver.py"
    )
    spec_path = spec_path or job.dir / "spec.json"
    log = job.dir / f"driver-{phase}.log"
    cmd = [str(job.env.python), "-I", str(driver), phase, str(spec_path)]
    if phase == "grade" and job.suite.id in SANDBOXED:
        work = Path(json.loads(spec_path.read_text())["work_dir"])
        work.mkdir(parents=True, exist_ok=True)
        reads = [job.env.venv, *python_home(job.env.python), DRIVERS, DATA, job.dir]
        cmd = sandbox(cmd, work, reads)
    with open(log, "a") as fh:
        fh.write(
            f"== {datetime.now(UTC).isoformat(timespec='seconds')} {' '.join(cmd)}\n"
        )
        fh.flush()
        res = subprocess.run(
            cmd,
            cwd=job.dir,
            stdout=fh,
            stderr=subprocess.STDOUT,
            env={**os.environ, **DRIVER_ENV},
        )
    if res.returncode != 0:
        raise RunError(f"{job.name}: driver {phase} exited {res.returncode}, see {log}")


def python_home(python: Path) -> list[Path]:
    homes = [python.resolve().parents[1]]
    linked = Path(os.readlink(python)).parents[1] if python.is_symlink() else None
    if linked is not None and linked.is_absolute() and linked not in homes:
        homes.append(linked)
    return homes


def sandbox(cmd: list[str], writable: Path, reads: Sequence[Path]) -> list[str]:
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        raise RunError("grading runs model-written code and needs bwrap to sandbox it")
    home = str(Path.home())
    args = [
        bwrap,
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin",
        "--setenv",
        "HOME",
        home,
    ]
    for key, value in DRIVER_ENV.items():
        args += ["--setenv", key, value]
    args += ["--ro-bind", "/usr", "/usr", "--ro-bind", "/etc", "/etc"]
    for link in ("bin", "lib", "lib64", "sbin"):
        if Path("/", link).is_symlink():
            args += ["--symlink", f"usr/{link}", f"/{link}"]
    args += ["--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", home]
    for path in reads:
        if path.is_symlink():
            args += ["--symlink", str(path.resolve()), str(path)]
        else:
            args += ["--ro-bind", str(path), str(path)]
    args += ["--bind", str(writable), str(writable)]
    args += [
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--chdir",
        str(writable),
    ]
    return [*args, *cmd]


def proxy_url(plan: Plan) -> str:
    return f"http://127.0.0.1:{plan.proxy_port}/v1"


def prepare(plan: Plan, manifest: Manifest) -> None:
    verify_harnesses(manifest)
    for env in {j.env.name: j.env for j in jobs(plan)}.values():
        env.build()
        env.versions()
    if any(j.suite.grader == "ifbench" for j in jobs(plan)):
        nltk_data()
    for job in jobs(plan):
        job.dir.mkdir(parents=True, exist_ok=True)
        srcs = sources(manifest, job.suite)
        spec = driver_spec(plan, job, srcs, proxy_url(plan))
        (job.dir / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
        if (
            job.suite.harness == "evalscope"
            and job.suite.datasets
            and not job.ids.exists()
        ):
            run_driver(job, "prepare")


def _host_port(value: str) -> tuple[str, int]:
    host, _, port = value.rpartition(":")
    return host or "127.0.0.1", int(port)


@contextmanager
def llama_server(plan: Plan, manifest: Manifest) -> Iterator[Upstream]:
    profile = SERVER_PROFILES[PROFILE]
    check_port(plan.port)
    if _healthy(plan.port):
        raise RunError(f"port {plan.port} is already serving")
    verify_arms(manifest, [Arm("tier1", plan.model, plan.drafter)])
    model = manifest.model(plan.model)
    drafter = manifest.model(plan.drafter) if plan.drafter else None
    binary = BUILD / "llama-server"
    cmd = [
        *server_command(binary, profile, model, drafter, plan.port, plan.alias),
        *SERVER_ARGS,
    ]
    server_env = {**profile.env, **SERVER_ENV}
    record = {"command": cmd, "env": server_env, "binary": _binary_info(binary)}
    (plan.path / "server.json").write_text(json.dumps(record, indent=2) + "\n")
    env = {**os.environ, **server_env}
    t0 = time.time()
    with (
        open(plan.path / "server.log", "a") as own,
        open(CANONICAL_LOG, "a") as canonical,
    ):
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
        )
        assert proc.stdout is not None
        tee = threading.Thread(
            target=_tee, args=(proc.stdout, [own, canonical]), daemon=True
        )
        tee.start()
        try:
            while not _healthy(plan.port):
                if proc.poll() is not None:
                    raise RunError(
                        f"llama-server exited {proc.returncode}, see "
                        f"{plan.path / 'server.log'}"
                    )
                if time.time() - t0 > HEALTH_TIMEOUT_S:
                    raise RunError("llama-server health timeout")
                time.sleep(1)
            if not _serves(plan.port, plan.alias):
                raise RunError(f"port {plan.port} answers, but not as {plan.alias}")
            yield Upstream("127.0.0.1", plan.port)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            tee.join(timeout=10)


@contextmanager
def upstream_for(plan: Plan, manifest: Manifest) -> Iterator[Upstream]:
    if plan.upstream:
        host, port = _host_port(plan.upstream)
        check_port(port)
        up = Upstream(host, port)
        reported = str(up.json("GET", "/props").get("model_path"))
        if not os.path.isabs(reported):
            raise RunError(f"{plan.upstream} reports a relative model path {reported}")
        served = os.path.realpath(reported)
        want = os.path.realpath(expected_model_file(plan, manifest))
        if served != want:
            raise RunError(f"{plan.upstream} serves {served}, plan wants {want}")
        yield up
    else:
        with llama_server(plan, manifest) as up:
            yield up


def expected_model_file(plan: Plan, manifest: Manifest) -> str:
    if plan.model == STUB_MODEL:
        return STUB_MODEL_FILE
    return str(manifest.model(plan.model).load[0])


def probe_budget(up: Upstream, alias: str, budget: int = 64) -> dict[str, Any]:
    body = {
        "model": alias,
        "messages": [
            {
                "role": "user",
                "content": "List every prime below 400, checking each one "
                "carefully, then give the count.",
            }
        ],
        **replace(Sampling(), reasoning_budget=budget, max_tokens=2048).body(),
        "seed": 7,
    }
    resp = up.json("POST", "/v1/chat/completions", body)
    message = resp["choices"][0]["message"]
    reasoning = message.get("reasoning_content") or ""
    tokens = len(up.json("POST", "/tokenize", {"content": reasoning})["tokens"])
    slack = 16
    if tokens > budget + slack:
        verdict = "not_enforced"
    elif tokens >= budget - slack:
        verdict = "enforced"
    else:
        verdict = "inconclusive"
    return {
        "budget": budget,
        "reasoning_tokens": tokens,
        "content_chars": len(message.get("content") or ""),
        "finish_reason": resp["choices"][0].get("finish_reason"),
        "verdict": verdict,
    }


def plan_manifest(plan: Plan) -> Manifest:
    path = Path(plan.manifest)
    raw = path.read_bytes()
    if not plan.manifest_sha256:
        raise RunError(f"{plan.path / 'plan.json'} records no manifest sha256")
    if hashlib.sha256(raw).hexdigest() != plan.manifest_sha256:
        raise RunError(f"{path} changed since the plan was made")
    return manifest_from_text(raw.decode())


def generate(plan: Plan, manifest: Manifest, probe: bool) -> None:
    verify_harnesses(manifest)
    todo = [j for j in jobs(plan) if not (j.dir / GENERATED).exists()]
    if not todo:
        return
    with upstream_for(plan, manifest) as up:
        if probe:
            result = probe_budget(up, plan.alias)
            (plan.path / "probe.json").write_text(json.dumps(result, indent=2) + "\n")
            if result["verdict"] != "enforced":
                raise RunError(f"reasoning budget not shown enforced: {result}")
        first = todo[0]
        policy = Policy(
            sampling_for(first.suite),
            SERVER_PROFILES[PROFILE].ctx_size,
            first.suite.answer_reserve,
            plan.run_seed,
        )
        proxy = Proxy(up, policy, Recorder(first.calls), first.name)
        check_port(plan.proxy_port)
        httpd = serve(proxy, plan.proxy_port)
        try:
            for job in todo:
                proxy.policy = Policy(
                    sampling_for(job.suite),
                    SERVER_PROFILES[PROFILE].ctx_size,
                    job.suite.answer_reserve,
                    plan.run_seed,
                )
                proxy.recorder = Recorder(job.calls)
                proxy.tag = job.name
                shutil.rmtree(job.work, ignore_errors=True)
                job.calls.unlink(missing_ok=True)
                run_driver(job, "generate")
                if proxy.recorder.mismatches:
                    raise RunError(
                        f"{job.name}: {proxy.recorder.mismatches} sampler mismatches, "
                        f"see {job.calls}"
                    )
                (job.dir / GENERATED).write_text(
                    datetime.now(UTC).isoformat(timespec="seconds") + "\n"
                )
        finally:
            httpd.shutdown()
            httpd.server_close()


def read_untrusted(path: Path) -> bytes:
    if path.parent.is_symlink():
        raise RunError(f"{path.parent} is a symlink")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise RunError(f"{path} is not a regular file")
        return f.read()


def grade(plan: Plan) -> None:
    verify_harnesses(plan_manifest(plan))
    for job in jobs(plan):
        if not (job.dir / GENERATED).exists():
            raise RunError(f"{job.name}: generation has not finished")
        run_driver(job, "grade")
        job.scores.write_bytes(read_untrusted(job.work / "scores.jsonl"))


def lane_command(plan_path: Path, probe: bool) -> list[str]:
    gp = shutil.which("gpu-policy") or "gpu-policy"
    cmd = [
        sys.executable,
        "-m",
        "model_lab.weights_lab.tier1",
        "generate",
        "--plan",
        str(plan_path),
    ]
    if not probe:
        cmd.append("--no-probe")
    return [gp, "run", "--need", str(LANE_NEED_MIB), "--wait", "--", *cmd]
