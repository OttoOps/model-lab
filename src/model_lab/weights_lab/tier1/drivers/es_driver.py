from __future__ import annotations

import ast
import importlib.metadata
import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ID_KEYS = ("question_id", "id", "key", "Record ID")
LCB_FIELDS = (
    "question_title",
    "question_content",
    "platform",
    "question_id",
    "contest_id",
    "contest_date",
    "starter_code",
    "difficulty",
    "public_test_cases",
    "private_test_cases",
    "metadata",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def read_parquet(paths: list[str]) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    for p in paths:
        rows.extend(pq.read_table(p).to_pylist())
    return rows


def prep_lcb(spec: dict[str, Any], out: Path) -> list[str]:
    sel = spec["selection"]
    ids = sel.get("ids")
    start = sel.get("params", {}).get("start_date")
    rows = []
    for path in spec["sources"][spec["primary"]]:
        for r in read_jsonl(Path(path)):
            if ids is not None and r["question_id"] not in ids:
                continue
            if start is not None and r["contest_date"][:10] < start:
                continue
            rows.append({k: r[k] for k in LCB_FIELDS})
    if ids is not None:
        order = {q: i for i, q in enumerate(ids)}
        rows.sort(key=lambda r: order[r["question_id"]])
        missing = set(ids) - {r["question_id"] for r in rows}
        if missing:
            raise SystemExit(f"lcb ids not found: {sorted(missing)}")
    else:
        rows.sort(key=lambda r: (r["contest_date"], r["question_id"]))
    write_jsonl(out / "default_test.jsonl", rows)
    return [r["question_id"] for r in rows]


def prep_copy(spec: dict[str, Any], out: Path, name: str, id_key: str) -> list[str]:
    src = spec["sources"][spec["primary"]]
    rows = (
        read_parquet(src) if src[0].endswith(".parquet") else read_jsonl(Path(src[0]))
    )
    ids = spec["selection"].get("ids")
    if ids is not None:
        by_id = {str(r[id_key]): r for r in rows}
        rows = [by_id[i] for i in ids]
    write_jsonl(out / name, rows)
    return [str(r[id_key]) for r in rows]


def prep_ifbench(spec: dict[str, Any], out: Path) -> list[str]:
    ids = prep_copy(spec, out, "default_train.jsonl", "key")
    upstream = {
        str(r["key"]): r
        for r in read_jsonl(Path(spec["sources"]["ifbench-upstream"][0]))
    }
    for r in read_jsonl(out / "default_train.jsonl"):
        u = upstream.get(str(r["key"]))
        if (
            u is None
            or u["prompt"] != r["prompt"]
            or u["instruction_id_list"] != r["instruction_id_list"]
        ):
            raise SystemExit(
                f"ifbench key {r['key']}: HF row differs from the upstream jsonl"
            )
    return ids


def prep_mrcr(spec: dict[str, Any], out: Path) -> list[str]:
    import tiktoken
    from evalscope.benchmarks.openai_mrcr.utils import get_chatml_tok_cnt
    from tokenizers import Tokenizer

    params = spec["selection"]["params"]
    enc = tiktoken.get_encoding("o200k_base")
    tokenizer = next(
        p for p in spec["sources"]["qwen4-tokenizer"] if p.endswith("/tokenizer.json")
    )
    qwen = Tokenizer.from_file(tokenizer)
    window = spec["prompt_window"]
    needles = params["needles"]
    paths = [
        p
        for p in spec["sources"][spec["primary"]]
        if any(f"/{n}needle/" in p for n in needles)
    ]
    rows = []
    for path in sorted(paths):
        for i, r in enumerate(read_parquet([path])):
            r["row"] = f"{Path(path).stem}:{i}"
            rows.append(r)
    rows = [r for r in rows if r["n_needles"] in needles]
    rows.sort(key=lambda r: (r["n_chars"], r["row"]))
    picked: list[dict[str, Any]] = []
    for lo, hi in params["bins"]:
        lo_chars, hi_chars = lo * 3, hi * 5
        n = 0
        for r in rows:
            if n >= params["per_bin"]:
                break
            if not lo_chars <= r["n_chars"] <= hi_chars:
                continue
            o200k = get_chatml_tok_cnt(r["prompt"], enc)
            if not lo < o200k <= hi:
                continue
            text = "".join(m["content"] for m in json.loads(r["prompt"]))
            qwen_tokens = len(qwen.encode(text, add_special_tokens=False).ids)
            if qwen_tokens > window:
                continue
            picked.append(
                {
                    **r,
                    "o200k_tokens": o200k,
                    "qwen_tokens": qwen_tokens,
                    "bin": [lo, hi],
                }
            )
            n += 1
        if n < params["per_bin"]:
            raise SystemExit(
                f"mrcr bin {lo}-{hi}: found {n} of {params['per_bin']} rows"
            )
    write_jsonl(out / "default_train.jsonl", picked)
    return [str(r["row"]) for r in picked]


PREP: dict[str, Callable[[dict[str, Any], Path], list[str]]] = {
    "lcb": prep_lcb,
    "gpqa": lambda s, o: prep_copy(s, o, "default_train.jsonl", "Record ID"),
    "mmlu-pro": lambda s, o: prep_copy(s, o, "default_test.jsonl", "question_id"),
    "ifbench": prep_ifbench,
    "mrcr": prep_mrcr,
}


def prepare(spec: dict[str, Any]) -> None:
    out = Path(spec["data_dir"])
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    ids = PREP[spec["suite"]](spec, tmp)
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    Path(spec["ids_path"]).write_text(json.dumps(ids))


def task_config(spec: dict[str, Any], phase: str) -> Any:
    from evalscope.config import TaskConfig

    grading = phase == "grade"
    return TaskConfig(
        model=spec["model"],
        api_url=spec["api_url"],
        api_key="local",
        eval_type="openai_api",
        datasets=[spec["benchmark"]],
        dataset_args={spec["benchmark"]: spec["dataset_args"]},
        generation_config=spec["generation_config"],
        eval_batch_size=spec["grade_workers"] if grading else 1,
        limit=spec.get("limit"),
        repeats=spec.get("repeats", 1),
        work_dir=spec["work_dir"],
        no_timestamp=True,
        use_cache=spec["work_dir"] if grading else None,
        rerun_review=grading,
        ignore_errors=False,
        seed=spec.get("seed", 42),
    )


def generate_only() -> None:
    from evalscope.evaluator.evaluator import DefaultEvaluator

    def process(self: Any, item: Any, model_prediction_dir: str) -> Any:
        state = self._predict_sample(item.sample, model_prediction_dir)
        with self._prediction_cache_lock:
            self.cache_manager.save_prediction_cache(
                item.subset, state, self.benchmark.save_metadata
            )
        item.prediction_persisted = True
        return state, None

    def aggregate(self: Any, *args: Any) -> dict[str, Any]:
        return {}

    def review(self: Any, *args: Any) -> Any:
        raise RuntimeError("review attempted during generation")

    DefaultEvaluator._process_work_item = process
    DefaultEvaluator._aggregate_scores = aggregate
    DefaultEvaluator._review_task_state = review


def lcb_error(meta: dict[str, Any]) -> str | None:
    if meta.get("error"):
        return str(meta["error"])
    runs = [x for row in meta.get("final_metadata") or [] for x in row]
    if any(x == "{}" for x in runs):
        return "the LiveCodeBench test framework raised"
    return None


def grade_only() -> None:
    from evalscope.evaluator.evaluator import DefaultEvaluator

    def predict(self: Any, *args: Any) -> Any:
        raise RuntimeError("grading found an item with no saved prediction")

    DefaultEvaluator._predict_sample = predict


def lcb_dates() -> None:
    from evalscope.benchmarks.live_code_bench import load_utils

    original = load_utils.filter_date

    def filter_date(
        contest_date: Any, start_date: str | None = None, end_date: str | None = None
    ) -> bool:
        if not isinstance(contest_date, str):
            contest_date = contest_date.isoformat()
        return bool(original(contest_date, start_date=start_date, end_date=end_date))

    load_utils.filter_date = filter_date


def upstream_ifbench(path: str, jsonl: str) -> None:
    sys.path.insert(0, path)
    import evaluation_lib as upstream
    from evalscope.benchmarks.ifbench import evaluation_lib as vendored

    rows = {str(r["key"]): r for r in read_jsonl(Path(jsonl))}

    def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
        row = rows[str(doc["key"])]
        inp = upstream.InputExample(
            key=row["key"],
            instruction_id_list=list(row["instruction_id_list"]),
            prompt=row["prompt"],
            kwargs=[dict(k) for k in row["kwargs"]],
        )
        out: dict[str, float] = {}
        for mode, fn in (
            ("strict", upstream.test_instruction_following_strict),
            ("loose", upstream.test_instruction_following_loose),
        ):
            res = fn(inp, {inp.prompt: results[0]})
            out[f"prompt_level_{mode}"] = float(res.follow_all_instructions)
            out[f"inst_level_{mode}"] = sum(res.follow_instruction_list) / len(
                res.follow_instruction_list
            )
        return out

    vendored.process_results = process_results


def _parse(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return value


def normalize(spec: dict[str, Any]) -> list[dict[str, Any]]:
    out = Path(spec["work_dir"])
    ids_path = Path(spec["ids_path"])
    ids = json.loads(ids_path.read_text()) if ids_path.exists() else None
    rows = []
    for path in sorted((out / "reviews").glob("*/*.jsonl")):
        subset = path.stem.removeprefix(spec["benchmark"] + "_")
        for rec in read_jsonl(path):
            ss = _parse(rec["sample_score"])
            score = ss["score"]
            values = score.get("value") or {}
            meta = ss.get("sample_metadata") or {}
            native = next(
                (
                    str(meta[k])
                    for k in ID_KEYS
                    if isinstance(meta, dict) and meta.get(k) is not None
                ),
                None,
            )
            group = int(ss.get("group_id", ss.get("sample_id", 0)))
            if native is None and ids is not None and len(ids) > group:
                native = str(ids[group])
            if spec["suite"] == "lcb" and lcb_error(score.get("metadata") or {}):
                raise SystemExit(
                    f"{path.name} index {rec.get('index')}: grader error: "
                    f"{lcb_error(score['metadata'])}"
                )
            main = spec.get("main_metric") or score.get("main_score_name")
            if main not in values:
                raise SystemExit(
                    f"{path.name} index {rec.get('index')}: no {main!r} score, grader "
                    f"failed: {score}"
                )
            rows.append(
                {
                    "subset": subset,
                    "item": native if native is not None else f"{subset}/{group}",
                    "group_id": group,
                    "generation": int(ss.get("generation_index") or 0),
                    "metric": main,
                    "score": float(values.get(main, 0.0)) if values else 0.0,
                    "values": {
                        k: float(v)
                        for k, v in values.items()
                        if isinstance(v, int | float)
                    },
                    "status": score.get("status"),
                    "extracted": str(score.get("extracted_prediction"))[:2000],
                    "target": str(rec.get("target"))[:2000],
                }
            )
    return rows


def _text_parts(content: Any, new: str) -> Any:
    if isinstance(content, str):
        return new
    parts = [p for p in content if p.get("type") != "text"]
    return parts + [
        {
            "type": "text",
            "text": new,
            "internal": None,
            "refusal": None,
            "citations": None,
        }
    ]


def inject(spec: dict[str, Any]) -> None:
    answers: dict[str, str] = json.loads(Path(spec["answers"]).read_text())
    preds_dir = Path(spec["work_dir"]) / "predictions"
    for path in sorted(preds_dir.glob("*/*.jsonl")):
        rows = read_jsonl(path)
        for r in rows:
            key = f"{path.stem}/{r['index']}"
            if key not in answers:
                raise SystemExit(f"no answer for prediction index {key} in {path.name}")
            mo = r["model_output"]
            msg = mo["choices"][0]["message"]
            msg["content"] = _text_parts(msg["content"], answers[key])
            mo["completion"] = answers[key]
            for m in reversed(r.get("messages") or []):
                if m.get("role") == "assistant":
                    m["content"] = _text_parts(m["content"], answers[key])
                    break
        write_jsonl(path, rows)
    shutil.rmtree(Path(spec["work_dir"]) / "reviews", ignore_errors=True)


def main() -> int:
    phase, spec_path = sys.argv[1], Path(sys.argv[2])
    spec = json.loads(spec_path.read_text())
    versions = {p: importlib.metadata.version(p) for p in ("evalscope", "bfcl-eval")}
    if versions["evalscope"] != spec["evalscope_version"]:
        raise SystemExit(
            f"evalscope {versions['evalscope']} != {spec['evalscope_version']}"
        )
    if phase == "prepare":
        prepare(spec)
    elif phase == "inject":
        inject(spec)
    elif phase in ("generate", "grade"):
        from evalscope.run import run_task

        if spec["suite"] == "lcb":
            lcb_dates()
        if phase == "generate":
            generate_only()
        else:
            grade_only()
        if phase == "grade" and spec.get("ifbench_path"):
            upstream_ifbench(
                spec["ifbench_path"], spec["sources"]["ifbench-upstream"][0]
            )
        run_task(task_config(spec, phase))
        if phase == "grade":
            write_jsonl(Path(spec["work_dir"]) / "scores.jsonl", normalize(spec))
    else:
        raise SystemExit(f"unknown phase {phase!r}")
    print(json.dumps({"phase": phase, "versions": versions}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
