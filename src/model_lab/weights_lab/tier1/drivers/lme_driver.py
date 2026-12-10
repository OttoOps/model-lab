from __future__ import annotations

import importlib.metadata
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

PROCESS_RE = re.compile(
    r"^process_results:\s*!function\s+common_utils\.(\w+)\s*$", re.M
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def pin_sources(spec: dict[str, Any]) -> None:
    import numpy as np
    from lm_eval.tasks.ruler import niah_utils, prepare_niah, qa_utils, vt_utils

    seed = int(spec["seed"])
    n = int(spec["samples"])
    random.seed(seed)
    np.random.seed(seed % 2**32)

    import pyarrow.parquet as pq

    essay_text = " ".join(pq.read_table(spec["essays"]).column("text").to_pylist())
    original_haystack = prepare_niah.get_haystack

    def get_haystack(type_haystack: str) -> Any:
        if type_haystack != "essay":
            return original_haystack(type_haystack)
        return re.sub(r"\s+", " ", essay_text).split(" ")

    prepare_niah.get_haystack = get_haystack
    niah_utils.get_haystack = get_haystack

    local = {"squad": spec["squad"], "hotpot": spec["hotpot"]}

    def download_json(url: str) -> Any:
        key = "squad" if "SQuAD" in url or "squad" in url else "hotpot"
        return json.loads(Path(local[key]).read_text())

    qa_utils.download_json = download_json
    qa_utils.SEED = seed
    for name in ("read_squad", "read_hotpotqa"):
        fn = getattr(qa_utils, name, None)
        if fn is not None and hasattr(fn, "cache_clear"):
            fn.cache_clear()

    gen = prepare_niah.generate_samples

    def niah_samples(*args: Any, **kwargs: Any) -> Any:
        kwargs["num_samples"] = min(int(kwargs.get("num_samples", n)), n)
        kwargs["random_seed"] = seed
        return gen(*args, **kwargs)

    niah_utils.generate_samples = niah_samples

    vt_gen = vt_utils.sys_vartrack_w_noise_random

    def vt_samples(*args: Any, **kwargs: Any) -> Any:
        kwargs["num_samples"] = min(int(kwargs.get("num_samples", n)), n)
        return vt_gen(*args, **kwargs)

    vt_utils.sys_vartrack_w_noise_random = vt_samples
    route_ruler_functions()


def route_ruler_functions() -> None:
    import importlib

    from lm_eval import utils

    original = utils.import_function

    def import_function(loader: Any, node: Any, yaml_path: Path) -> Any:
        *module, name = loader.construct_scalar(node).split(".")
        if Path(yaml_path).parent.name == "ruler" and len(module) == 1:
            return getattr(
                importlib.import_module(f"lm_eval.tasks.ruler.{module[0]}"), name
            )
        return original(loader, node, yaml_path)

    utils.import_function = import_function


def drop_prefill() -> None:
    from lm_eval.api.task import ConfigurableTask

    original = ConfigurableTask.doc_to_prefix

    def no_prefix(self: Any, doc: Any) -> None:
        original(self, doc)
        return None

    ConfigurableTask.doc_to_prefix = no_prefix


def generate(spec: dict[str, Any]) -> None:
    import lm_eval

    pin_sources(spec)
    drop_prefill()
    model_args = {
        "model": spec["model"],
        "base_url": spec["api_url"],
        "num_concurrent": 1,
        "max_retries": 1,
        "timeout": 21600,
        "tokenizer_backend": None,
        "tokenized_requests": False,
    }
    results = lm_eval.simple_evaluate(
        model="local-chat-completions",
        model_args=model_args,
        tasks=list(spec["tasks"]),
        limit=spec.get("limit"),
        gen_kwargs=spec["gen_kwargs"],
        apply_chat_template=True,
        predict_only=True,
        log_samples=True,
        metadata={
            "max_seq_lengths": [int(spec["length"])],
            "tokenizer": spec["tokenizer"],
        },
        random_seed=int(spec["seed"]),
        numpy_random_seed=int(spec["seed"]),
        torch_random_seed=int(spec["seed"]),
        fewshot_random_seed=int(spec["seed"]),
    )
    out = Path(spec["work_dir"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "samples.jsonl", "w") as f:
        for task, samples in (results or {}).get("samples", {}).items():
            for s in samples:
                f.write(
                    json.dumps(
                        {
                            "task": task,
                            "doc_id": s["doc_id"],
                            "doc": {
                                k: s["doc"][k]
                                for k in ("index", "outputs", "max_length", "length")
                                if k in s["doc"]
                            },
                            "response": s["resps"][0][0]
                            if s["resps"] and s["resps"][0]
                            else "",
                        },
                        default=str,
                    )
                    + "\n"
                )


def scorers() -> dict[str, Any]:
    from lm_eval.tasks.ruler import common_utils

    root = Path(common_utils.__file__).parent
    texts = {path.name: path.read_text() for path in root.glob("*.yaml")}

    def scorer(name: str) -> str | None:
        text = texts[name]
        fn = PROCESS_RE.search(text)
        if fn:
            return fn.group(1)
        parent = re.search(r"^include:\s*(\S+)\s*$", text, re.M)
        return scorer(parent.group(1)) if parent else None

    out: dict[str, Any] = {}
    for name, text in texts.items():
        task = re.search(r"^task:\s*(\S+)\s*$", text, re.M)
        fn_name = scorer(name)
        if task and fn_name:
            out[task.group(1)] = getattr(common_utils, fn_name)
    return out


def grade(spec: dict[str, Any]) -> None:
    table = scorers()
    out = Path(spec["work_dir"])
    rows = []
    for s in read_jsonl(out / "samples.jsonl"):
        metrics = table[s["task"]](s["doc"], [s["response"]])
        length = str(s["doc"]["max_length"])
        rows.append(
            {
                "subset": f"{s['task']}@{length}",
                "item": f"{s['task']}@{length}/{s['doc_id']}",
                "group_id": int(s["doc_id"]),
                "generation": 0,
                "metric": "string_match",
                "score": float(metrics[length]),
                "values": {"string_match": float(metrics[length])},
                "status": "success",
                "extracted": s["response"][:2000],
                "target": json.dumps(s["doc"]["outputs"]),
            }
        )
    with open(out / "scores.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def inject(spec: dict[str, Any]) -> None:
    answers: dict[str, str] = json.loads(Path(spec["answers"]).read_text())
    path = Path(spec["work_dir"]) / "samples.jsonl"
    rows = read_jsonl(path)
    for r in rows:
        r["response"] = answers[f"{r['task']}/{r['doc_id']}"]
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> int:
    phase, spec_path = sys.argv[1], Path(sys.argv[2])
    spec = json.loads(spec_path.read_text())
    version = importlib.metadata.version("lm-eval")
    if version != spec["lm_eval_version"]:
        raise SystemExit(f"lm-eval {version} != {spec['lm_eval_version']}")
    phases = {"generate": generate, "grade": grade, "inject": inject}
    if phase not in phases:
        raise SystemExit(f"unknown phase {phase!r}")
    phases[phase](spec)
    print(json.dumps({"phase": phase, "lm_eval": version}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
