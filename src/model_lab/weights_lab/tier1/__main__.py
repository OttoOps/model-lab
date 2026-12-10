from __future__ import annotations

import argparse
import json
import secrets
import signal
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from model_lab.weights_lab.manifest import (
    DEFAULT_MANIFEST,
    ManifestError,
    load_manifest,
)
from model_lab.weights_lab.speedrun import DEFAULT_PORT
from model_lab.weights_lab.tier1 import report
from model_lab.weights_lab.tier1.env import ENVS, IFBENCH, EnvError, nltk_data
from model_lab.weights_lab.tier1.graders import GraderCheckError, check_graders
from model_lab.weights_lab.tier1.pins import (
    PinError,
    fetch,
    remote_dataset,
    sha256_file,
)
from model_lab.weights_lab.tier1.runner import (
    DATA_SEED,
    Plan,
    RunError,
    generate,
    grade,
    lane_command,
    plan_manifest,
    prepare,
)
from model_lab.weights_lab.tier1.suites import SUITES

REPO = Path(__file__).resolve().parents[4]
DOCS = REPO / "docs/weights-lab/tier1"
RUNS = Path.home() / ".cache/weights-lab/tier1/runs"
DEFAULT_MODEL = "q4_k_s-hcq8"
DEFAULT_DRAFTER = "dflash2-q8_0-mv48k"


def _terminate(signum: int, frame: object) -> None:
    raise SystemExit(128 + signum)


def _suites(value: str) -> tuple[str, ...]:
    ids = tuple(s for s in value.split(",") if s) if value != "all" else tuple(SUITES)
    unknown = [s for s in ids if s not in SUITES]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown suites {unknown}; known: {sorted(SUITES)}"
        )
    return ids


def main(argv: Sequence[str] | None = None) -> int:
    if signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
        signal.signal(signal.SIGTERM, _terminate)
    try:
        return _main(argv)
    except (EnvError, GraderCheckError, ManifestError, PinError, RunError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _main(argv: Sequence[str] | None) -> int:
    parser = argparse.ArgumentParser(prog="python -m model_lab.weights_lab.tier1")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "env", help="build the hash-locked harness venvs and the IFBench checkout"
    )

    p_fetch = sub.add_parser("fetch", help="download and verify the pinned datasets")
    p_fetch.add_argument("--suites", type=_suites, default=tuple(SUITES))

    p_run = sub.add_parser("run", help="prepare, generate, grade and report suites")
    p_run.add_argument("--suites", type=_suites, required=True)
    p_run.add_argument("--tier", choices=("smoke", "full"), default="smoke")
    p_run.add_argument("--model", default=DEFAULT_MODEL)
    p_run.add_argument(
        "--drafter", default=DEFAULT_DRAFTER, help="'none' serves without one"
    )
    p_run.add_argument("--out", type=Path, help=f"run directory (default under {RUNS})")
    p_run.add_argument("--repeats", type=int, default=1)
    p_run.add_argument("--seed", type=int, help="sampling seed root (default: random)")
    p_run.add_argument("--data-seed", type=int, default=DATA_SEED)
    p_run.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_run.add_argument("--proxy-port", type=int, default=DEFAULT_PORT + 1)
    p_run.add_argument(
        "--upstream", help="host:port of a server already running; nothing is launched"
    )
    p_run.add_argument(
        "--no-lane", action="store_true", help="the caller already holds the GPU lane"
    )
    p_run.add_argument(
        "--no-probe", action="store_true", help="skip the reasoning-budget probe"
    )
    p_run.add_argument(
        "--publish", type=Path, help="copy the results to this directory"
    )

    p_gen = sub.add_parser(
        "generate", help="generation only, for a run already prepared"
    )
    p_gen.add_argument("--plan", type=Path, required=True)
    p_gen.add_argument("--no-probe", action="store_true")

    p_grade = sub.add_parser(
        "grade", help="grade and report a run whose generation finished"
    )
    p_grade.add_argument("--plan", type=Path, required=True)
    p_grade.add_argument("--publish", type=Path)

    p_check = sub.add_parser(
        "check-graders", help="gold (100%%) and empty (0%%) checks, CPU only"
    )
    p_check.add_argument("--suites", type=_suites, default=tuple(SUITES))
    p_check.add_argument("--work", type=Path, default=RUNS / "grader-checks")
    p_check.add_argument("--out", type=Path, default=DOCS / "grader-checks.json")

    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)

    if args.command == "env":
        for env in ENVS.values():
            env.build()
            print(
                json.dumps(
                    {"env": env.name, "venv": str(env.venv), "versions": env.versions()}
                )
            )
        print(json.dumps({"checkout": str(IFBENCH.ensure()), "commit": IFBENCH.commit}))
        print(json.dumps({"nltk_data": str(nltk_data())}))
        return 0

    if args.command == "fetch":
        ids = sorted({d for s in args.suites for d in SUITES[s].datasets})
        for d in ids:
            files = fetch(remote_dataset(manifest, d))
            print(json.dumps({"dataset": d, "files": len(files)}))
        return 0

    if args.command == "check-graders":
        result = check_graders(list(args.suites), manifest, args.manifest, args.work)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"pass": result["pass"], "out": str(args.out)}))
        return 0 if result["pass"] else 1

    if args.command == "generate":
        plan = Plan.load(args.plan)
        generate(plan, plan_manifest(plan), probe=not args.no_probe)
        return 0

    if args.command == "grade":
        plan = Plan.load(args.plan)
        manifest = plan_manifest(plan)
        grade(plan)
        report.write(plan, manifest, args.publish)
        return 0

    if args.repeats > 1 and "ruler" in args.suites:
        parser.error("RULER runs one sample per item; run it without --repeats")
    seed = args.seed if args.seed is not None else secrets.randbelow(2**31)
    drafter = None if args.drafter == "none" else args.drafter
    out = args.out or RUNS / f"{args.model}-{args.tier}-{seed}"
    plan = Plan(
        run_dir=str(out.resolve()),
        model=args.model,
        drafter=drafter,
        suites=args.suites,
        tier=args.tier,
        run_seed=seed,
        data_seed=args.data_seed,
        repeats=args.repeats,
        port=args.port,
        proxy_port=args.proxy_port,
        upstream=args.upstream,
        alias=f"wl-tier1-{args.model}",
        manifest=str(args.manifest.resolve()),
        manifest_sha256=sha256_file(args.manifest),
    )
    saved = plan.path / "plan.json"
    if saved.exists() and json.loads(saved.read_text()) != plan.as_json():
        raise RunError(f"{plan.path} holds a different plan; pass a new --out")
    plan_path = plan.save()
    prepare(plan, manifest)
    if args.upstream or args.no_lane:
        generate(plan, manifest, probe=not args.no_probe)
    else:
        res = subprocess.run(lane_command(plan_path, probe=not args.no_probe), cwd=REPO)
        if res.returncode != 0:
            raise RunError(f"generation exited {res.returncode}")
    grade(plan)
    report.write(plan, manifest, args.publish)
    print(
        json.dumps({"run": str(plan.path), "summary": str(plan.path / "summary.json")})
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
