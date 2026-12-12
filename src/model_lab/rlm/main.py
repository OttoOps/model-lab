"""
RLM Trainer - full pipeline entry point.

Usage:
    python -m model_lab.rlm.main tasks            - Generate synthetic long-context tasks
    python -m model_lab.rlm.main reasoning-tasks  - Generate tasks requiring llm_query() sub-calls
    python -m model_lab.rlm.main generate         - Run teacher model on tasks, collect trajectories
    python -m model_lab.rlm.main generate --tasks niah  - Generate for specific task type only
    python -m model_lab.rlm.main evaluate         - Score results against expected answers
    python -m model_lab.rlm.main convert          - Convert correct trajectories to SFT format
    python -m model_lab.rlm.main fix              - Fix up 8B model trajectories for SFT
    python -m model_lab.rlm.main dpo              - Build DPO preference pairs from good/bad trajectories
    python -m model_lab.rlm.main benchmark --model MODEL --url URL  - Benchmark a model on the task set
    python -m model_lab.rlm.main all              - Run the full pipeline
"""  # noqa: E501  # printed as the CLI usage text, see #15

import sys


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "tasks":
        from model_lab.tasks.make_tasks import main as make

        make()

    elif cmd == "reasoning-tasks":
        from model_lab.tasks.make_reasoning_tasks import main as make

        make()

    elif cmd == "generate":
        import argparse

        from model_lab.rlm.generate import run_all

        parser = argparse.ArgumentParser()
        parser.add_argument("--quiet", action="store_true")
        parser.add_argument("--tasks", default=None)
        parser.add_argument("--max-depth", type=int, default=3)
        parser.add_argument("--max-iterations", type=int, default=10)
        parser.add_argument("--timeout", type=int, default=600)
        args = parser.parse_args(sys.argv[2:])
        run_all(
            verbose=not args.quiet,
            filter_type=args.tasks,
            max_depth=args.max_depth,
            max_iterations=args.max_iterations,
            timeout=args.timeout,
        )

    elif cmd == "evaluate":
        from pathlib import Path

        from model_lab.rlm.evaluate import evaluate

        evaluate(Path("trajectories/results/run_results.json"))

    elif cmd == "convert":
        from model_lab.rlm.convert_to_sft import convert_all

        convert_all()

    elif cmd == "fix":
        from model_lab.rlm.fix_trajectories import main as fix

        fix()

    elif cmd == "dpo":
        from model_lab.rlm.convert_to_dpo import convert_dpo

        convert_dpo()

    elif cmd == "benchmark":
        import argparse

        from model_lab.rlm.benchmark import run_benchmark

        parser = argparse.ArgumentParser()
        parser.add_argument("--model", required=True)
        parser.add_argument("--url", required=True)
        parser.add_argument("--tasks", default=None)
        parser.add_argument("--quiet", action="store_true")
        parser.add_argument("--max-depth", type=int, default=3)
        parser.add_argument("--max-iterations", type=int, default=10)
        parser.add_argument("--timeout", type=int, default=600)
        args = parser.parse_args(sys.argv[2:])
        run_benchmark(
            args.model,
            args.url,
            args.tasks,
            verbose=not args.quiet,
            max_depth=args.max_depth,
            max_iterations=args.max_iterations,
            timeout=args.timeout,
        )

    elif cmd == "all":
        from pathlib import Path

        from model_lab.rlm.convert_to_sft import convert_all
        from model_lab.rlm.evaluate import evaluate
        from model_lab.rlm.generate import run_all
        from model_lab.tasks.make_tasks import main as make_tasks

        print("=== Step 1: Generate tasks ===")
        make_tasks()

        print("\n=== Step 2: Generate trajectories ===")
        run_all(verbose=True, max_depth=3)

        print("\n=== Step 3: Evaluate results ===")
        evaluate(Path("trajectories/results/run_results.json"))

        print("\n=== Step 4: Convert to SFT format ===")
        convert_all()

    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
