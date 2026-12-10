from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import shutil
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gguf import GGUFReader

from model_lab.weights_lab.hashing import FileStamp, HashCache
from model_lab.weights_lab.manifest import Manifest, verify_files
from model_lab.weights_lab.tier0 import analyze, sources
from model_lab.weights_lab.tier0.build import Tier0Spec, build_spec, save_spec
from model_lab.weights_lab.tier0.config import Tier0Config
from model_lab.weights_lab.tier0.report import write_report
from model_lab.weights_lab.tier0.runner import (
    CACHE_ROOT,
    ENV_FILTER,
    ScoreRun,
    context_for,
    make_tokenizer,
    run_score,
    score_command,
    tap_binary,
    tap_source_sha,
)
from model_lab.weights_lab.tier0.tapio import (
    TapSeq,
    perplexity_ref_offset,
    perplexity_ref_tokens,
    read_greedy,
    read_records,
    spec_bytes,
)

STATE_ROOT = CACHE_ROOT / "tier0"
BASELINE_HINT = "run python -m model_lab.weights_lab.tier0 baseline"
Json = dict[str, Any]


class ScreenError(RuntimeError):
    pass


@dataclass(frozen=True)
class Context:
    cfg: Tier0Config
    manifest: Manifest
    cache: HashCache
    lane: bool


def _check_stock(ctx: Context) -> list[Path]:
    """Stock's files, verified against the manifest, in loader order."""
    model = ctx.manifest.model(ctx.cfg.model)
    bad = [
        c
        for c in verify_files(ctx.manifest, ctx.cache, model.load_files())
        if c.status != "ok"
    ]
    if bad:
        raise ScreenError(
            "; ".join(f"{c.file.path}: {c.status} {c.detail}".strip() for c in bad)
        )
    files = list(model.load)
    return loader_files(files, gguf_identity(files[0])[2])


def gguf_identity(path: Path) -> tuple[int, str, int]:
    """Vocabulary size, a hash of the token strings in id order, and the
    split.count the loader reads from the first file."""
    reader = GGUFReader(path, "r")
    field = reader.fields["tokenizer.ggml.tokens"]
    h = hashlib.sha256()
    for i in field.data:
        h.update(bytes(field.parts[i]))
        h.update(b"\0")
    split = reader.fields.get("split.count")
    n_split = int(split.contents()) if split is not None else 1
    return len(field.data), h.hexdigest(), n_split


def is_ple_only(path: Path) -> bool:
    """The loader's test for a file holding only the per-layer embedding table."""
    tensors = GGUFReader(path, "r").tensors
    return len(tensors) == 1 and tensors[0].name == "per_layer_token_embd.weight"


def loader_files(files: Sequence[Path], n_split: int) -> list[Path]:
    """The files the pinned llama.cpp loader opens for `-m files[0]` plus the
    rest as `--shard`, in its order. Split backbone names come from shard 1's
    prefix and a given file with the same name replaces that entry; given files
    matching no backbone name are appended as extras. When an extra holds only
    the per-layer embedding table, the loader skips backbone splits that are
    not on disk. Any other backbone file must be given, so the screen hashes
    all of what the loader opens."""
    if n_split <= 1:
        return list(files)
    suffix = f"-00001-of-{n_split:05d}.gguf"
    first = str(files[0])
    if not first.endswith(suffix):
        if len(files) != n_split:
            raise ScreenError(
                f"{files[0]} declares {n_split} splits, but {len(files)} files "
                "were given"
            )
        return list(files)
    prefix = first[: -len(suffix)]
    backbone = [
        Path(f"{prefix}-{i:05d}-of-{n_split:05d}.gguf") for i in range(1, n_split + 1)
    ]
    names = [b.name for b in backbone]
    given: set[int] = set()
    extras: list[Path] = []
    for f in files:
        if f.name not in names:
            extras.append(f)
            continue
        i = names.index(f.name)
        if i in given:
            raise ScreenError(f"two given files are named {f.name}")
        backbone[i] = f
        given.add(i)
    skippable = any(is_ple_only(f) for f in extras)
    opened = []
    for i, f in enumerate(backbone):
        if i in given:
            opened.append(f)
        elif f.exists() or not skippable:
            raise ScreenError(
                f"the loader would also open {f}: pass every split with --shard, "
                "so the screen hashes what the loader opens"
            )
    return opened + extras


def ref_bytes(spec: Tier0Spec, n_vocab: int) -> int:
    """Size of the uint16 reference llama-tap writes for this spec."""
    rows = sum(s.n_scored for s in spec.seqs if s.ref)
    return rows * (2 * ((n_vocab + 1) // 2) + 4) * 2


def fingerprint(ctx: Context, spec: Tier0Spec, files: Sequence[Path]) -> Json:
    """Everything a stored stock reference depends on beyond the spec tokens."""
    n_vocab, vocab, _ = gguf_identity(files[0])
    return {
        "spec_sha256": spec.sha256(),
        "files": [str(f) for f in files],
        "file_sha256": [ctx.cache.sha256(f) for f in files],
        "tap_source_sha": tap_source_sha(),
        "run": {
            "n_ctx": context_for(spec.max_len()),
            "batch": ctx.cfg.run.batch,
            "ubatch": ctx.cfg.run.ubatch,
            "extra_args": list(ctx.cfg.run.extra_args),
        },
        "n_vocab": n_vocab,
        "vocab_sha256": vocab,
        "env_filter": list(ENV_FILTER),
    }


def _build(ctx: Context) -> tuple[Tier0Spec, list[Path]]:
    files = _check_stock(ctx)
    spec = build_spec(
        ctx.cfg, ctx.manifest, ctx.cache, make_tokenizer(tap_binary(), files)
    )
    return spec, files


def prepare(ctx: Context) -> tuple[Tier0Spec, Path, list[Path]]:
    spec, files = _build(ctx)
    return spec, save_spec(spec, STATE_ROOT / ctx.cfg.model), files


def _score(
    ctx: Context,
    files: Sequence[Path],
    spec_path: Path,
    out: Path,
    max_len: int,
    ref_in: Path | None = None,
    ref_offset: int = 0,
    ref_out: Path | None = None,
    tail_in: Path | None = None,
    tail_out: Path | None = None,
) -> float:
    out.mkdir(parents=True, exist_ok=True)
    run = ScoreRun(
        spec_path,
        out / "records.bin",
        out / "greedy.bin",
        out / "tap.log",
        ref_in,
        ref_offset,
        ref_out,
        tail_in,
        tail_out,
    )
    cmd = score_command(
        tap_binary(), files, run, context_for(max_len), ctx.cfg.run, ctx.lane
    )
    t0 = time.monotonic()
    run_score(cmd, run.log)
    return time.monotonic() - t0


def _bf16_spec(
    ctx: Context, spec: Tier0Spec, state: Path
) -> tuple[Path, Path, int, list[int]]:
    ds = sources.dataset(ctx.manifest, ctx.cfg.bf16.dataset)
    ref = ds.files[0]
    sources.verify_file(ref, ctx.cache)
    idx = [i for i, e in spec.slices.items() if e.slice == ctx.cfg.bf16.slice]
    n_ctx, _, _, offset = perplexity_ref_offset(ref.path)
    header = perplexity_ref_tokens(ref.path)
    seqs = [spec.seqs[i] for i in idx]
    if [list(s.tokens) for s in seqs] != header[: len(seqs)] or len(seqs) != len(
        header
    ):
        raise ScreenError(
            f"{ref.path}: token header does not match the {ctx.cfg.bf16.slice} slice"
        )
    if any(s.ranges != ((n_ctx // 2, n_ctx - 1),) for s in seqs):
        raise ScreenError(
            f"{ctx.cfg.bf16.slice} slice does not score llama-perplexity's positions"
        )
    path = state / "bf16-spec.bin"
    path.write_bytes(
        spec_bytes(
            [TapSeq(s.tokens, s.ranges, ref=True) for s in seqs],
            spec.watch,
            0,
        )
    )
    return path, ref.path, offset, idx


def _pins(ctx: Context, spec: Tier0Spec) -> Json:
    ds_ids = {ctx.cfg.traces.dataset, *(s.dataset for s in ctx.cfg.slices)}
    return {
        "config_sha256": ctx.cfg.digest(),
        "spec_sha256": spec.sha256(),
        "tap_source_sha": tap_source_sha(),
        "serving_fork": next(
            p.commit for p in ctx.manifest.llama_cpp if p.id == "serving-fork"
        ),
        "datasets": [sources.dataset(ctx.manifest, d).pins() for d in sorted(ds_ids)],
    }


def baseline(ctx: Context, out: Path, bf16: bool) -> Json:
    t0 = time.monotonic()
    spec, files = _build(ctx)
    state = STATE_ROOT / ctx.cfg.model / spec.sha256()[:16]
    state.mkdir(parents=True, exist_ok=True)
    with _stock_lock(state, exclusive=True):
        _remove_stale_generations(state)
    save_spec(spec, STATE_ROOT / ctx.cfg.model)
    fp = fingerprint(ctx, spec, files)
    need = ref_bytes(spec, fp["n_vocab"])
    free = shutil.disk_usage(state).free
    if free < need + (4 << 30):
        raise ScreenError(
            f"{state} has {free / 2**30:.1f} GiB free; the stock reference needs "
            f"{need / 2**30:.1f} GiB plus 4 GiB of headroom"
        )
    stock = state / f"gen-{os.getpid()}-{time.strftime('%Y%m%dT%H%M%S')}"
    try:
        report = _baseline_run(ctx, spec, files, state, stock, need, bf16)
        report["timing_s"]["total"] = round(time.monotonic() - t0, 1)
        (stock / "meta.json").write_text(json.dumps(fp, indent=1))
        _publish(state, stock)
    except BaseException:
        with _stock_lock(state, exclusive=True):
            if (state / "stock").resolve() != stock.resolve():
                _remove_generation(stock)
        raise
    write_report(report, out)
    return report


@contextlib.contextmanager
def _stock_lock(state: Path, exclusive: bool) -> Iterator[None]:
    """Held shared while a screen resolves `stock` and pins that generation,
    and exclusive while a baseline swaps `stock` or removes generations. No
    holder waits on anything else, such as the GPU lane, while holding it."""
    with (state / "stock.lock").open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _publish(state: Path, gen: Path) -> None:
    """Point `stock` at a complete generation with one atomic rename, then
    remove the generation it replaced."""
    live = state / "stock"
    link = state / f"stock.link-{os.getpid()}"
    with _stock_lock(state, exclusive=True):
        _check_layout(live)
        old = live.resolve() if live.is_symlink() else None
        try:
            link.unlink(missing_ok=True)
            link.symlink_to(gen.name)
            os.replace(link, live)
        finally:
            link.unlink(missing_ok=True)
        if old is not None and old != gen.resolve():
            _remove_generation(old)


def _gen_lock(gen: Path, exclusive: bool, wait: bool) -> int | None:
    """A flock on the generation directory itself, so taking it writes nothing
    on a full disk. A screen holds it shared until it has read the generation;
    a generation is removed only under it taken exclusive without waiting, so a
    pinned generation survives until the next baseline after the screen. None
    when the generation is gone or, without waiting, when it is pinned."""
    try:
        fd = os.open(gen, os.O_RDONLY | os.O_DIRECTORY)
    except FileNotFoundError:
        return None
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    try:
        fcntl.flock(fd, mode if wait else mode | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def _remove_generation(gen: Path) -> None:
    fd = _gen_lock(gen, exclusive=True, wait=False)
    if fd is not None:
        try:
            shutil.rmtree(gen, ignore_errors=True)
        finally:
            os.close(fd)


@contextlib.contextmanager
def _pin_stock(state: Path) -> Iterator[Path]:
    live = state / "stock"
    with _stock_lock(state, exclusive=False):
        _check_layout(live)
        gen = live.resolve() if live.is_symlink() else None
        fd = None if gen is None else _gen_lock(gen, exclusive=False, wait=True)
    if gen is None or fd is None:
        raise ScreenError(f"no stock baseline in {state}: {BASELINE_HINT}")
    try:
        yield gen
    finally:
        os.close(fd)


def _stamps(files: Sequence[Path]) -> list[FileStamp | None]:
    out: list[FileStamp | None] = []
    for f in files:
        try:
            out.append(FileStamp.of(f))
        except OSError:
            out.append(None)
    return out


def _check_layout(live: Path) -> None:
    if live.exists() and not live.is_symlink():
        raise ScreenError(
            f"{live} is a directory from an older layout: move it aside, then "
            "run the baseline again"
        )


def _remove_stale_generations(state: Path) -> None:
    """Generations and link temporaries left by a baseline that died before
    publishing. The caller holds the stock lock exclusive, so the live target
    cannot change underneath."""
    live = state / "stock"
    _check_layout(live)
    target = live.resolve() if live.is_symlink() else None
    for path in [*state.glob("gen-*"), *state.glob("stock.link-*")]:
        pid = path.name.split("-")[1]
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        if Path(f"/proc/{pid}").exists():
            continue
        if path.is_symlink():
            path.unlink()
        elif path.resolve() != target:
            _remove_generation(path)


def _baseline_run(
    ctx: Context,
    spec: Tier0Spec,
    files: Sequence[Path],
    state: Path,
    stock: Path,
    need: int,
    bf16: bool,
) -> Json:
    elapsed = _score(
        ctx,
        files,
        state / "spec.bin",
        stock,
        spec.max_len(),
        ref_out=stock / "ref.bin",
        tail_out=stock / "ref-tail.bin",
    )
    if (stock / "ref.bin").stat().st_size != need:
        raise ScreenError(f"{stock}/ref.bin is not {need} bytes")
    infos = analyze.seq_infos(spec.to_json())
    _, recs = read_records(stock / "records.bin")
    per_seq = analyze.by_seq(recs, len(spec.seqs))
    traces = analyze.trace_stats(
        infos, per_seq, spec.watch, ctx.cfg.traces.decision_margin
    )
    report: Json = {
        "kind": "stock",
        "model": ctx.cfg.model,
        "files": [str(f) for f in files],
        "pins": _pins(ctx, spec),
        "config": ctx.cfg.summary(),
        "skipped": spec.skipped,
        "hotspots": {"traces": traces, "items": analyze.item_summary(traces)},
        "drift": analyze.slice_stock(infos, per_seq),
        "timing_s": {"tap": round(elapsed, 1)},
    }
    if bf16:
        report["bf16"], report["timing_s"]["bf16"] = _run_bf16(
            ctx, spec, state, files, stock
        )
    return report


def _run_bf16(
    ctx: Context, spec: Tier0Spec, state: Path, files: Sequence[Path], run_dir: Path
) -> tuple[Json, float]:
    path, ref, offset, idx = _bf16_spec(ctx, spec, state)
    out = run_dir / "bf16"
    elapsed = _score(
        ctx,
        files,
        path,
        out,
        max(len(spec.seqs[i].tokens) for i in idx),
        ref_in=ref,
        ref_offset=offset,
    )
    _, recs = read_records(out / "records.bin")
    return analyze.bf16_drift(recs), round(elapsed, 1)


def screen(
    ctx: Context,
    candidate: Path,
    shards: Sequence[Path] | None,
    out: Path | None,
    bf16: bool,
) -> Json:
    t0 = time.monotonic()
    spec, state, stock_files = prepare(ctx)
    with _pin_stock(state) as stock:
        return _screen(
            ctx, spec, state, stock, stock_files, candidate, shards, out, bf16, t0
        )


def _screen(
    ctx: Context,
    spec: Tier0Spec,
    state: Path,
    stock: Path,
    stock_files: Sequence[Path],
    candidate: Path,
    shards: Sequence[Path] | None,
    out: Path | None,
    bf16: bool,
    t0: float,
) -> Json:
    if not (stock / "meta.json").is_file():
        raise ScreenError(f"no stock baseline in {state}: {BASELINE_HINT}")
    meta = json.loads((stock / "meta.json").read_text())
    current = fingerprint(ctx, spec, stock_files)
    stale = [k for k in current if meta.get(k) != current[k]]
    if stale:
        raise ScreenError(
            f"stock baseline in {stock} was made with different {', '.join(stale)}: "
            f"{BASELINE_HINT} again"
        )
    n_vocab, vocab, n_split = gguf_identity(candidate)
    if (n_vocab, vocab) != (meta["n_vocab"], meta["vocab_sha256"]):
        raise ScreenError(f"{candidate} does not have stock's vocabulary")
    given = [candidate, *(shards if shards is not None else stock_files[1:])]
    files = loader_files(given, n_split)
    stamps = _stamps(files)
    file_sha = [ctx.cache.sha256(f) for f in files]
    cand_sha = hashlib.sha256("\n".join(file_sha).encode()).hexdigest()
    stamp = time.strftime("%Y%m%dT%H%M%S")
    run_dir = state / "runs" / f"{cand_sha[:16]}-{stamp}-{os.getpid()}"
    if out is None:
        out = run_dir / "report"
    elapsed = _score(
        ctx,
        files,
        state / "spec.bin",
        run_dir,
        spec.max_len(),
        ref_in=stock / "ref.bin",
        tail_in=stock / "ref-tail.bin",
    )
    if loader_files(given, n_split) != files:
        raise ScreenError(
            "the split files beside the candidate changed while it was scored"
        )
    infos = analyze.seq_infos(spec.to_json())
    n = len(spec.seqs)
    _, s_recs = read_records(stock / "records.bin")
    _, c_recs = read_records(run_dir / "records.bin")
    s_seq, c_seq = analyze.by_seq(s_recs, n), analyze.by_seq(c_recs, n)
    tau = ctx.cfg.traces.decision_margin
    per = analyze.trace_deltas(infos, s_seq, c_seq, spec.watch, tau)
    drift = analyze.slice_drift(
        infos,
        s_seq,
        c_seq,
        read_greedy(stock / "greedy.bin"),
        read_greedy(run_dir / "greedy.bin"),
    )
    report: Json = {
        "kind": "screen",
        "model": ctx.cfg.model,
        "candidate": {
            "files": [str(f) for f in files],
            "file_sha256": file_sha,
            "sha256": cand_sha,
        },
        "stock_files": [str(f) for f in stock_files],
        "pins": _pins(ctx, spec),
        "config": ctx.cfg.summary(),
        "hotspots": {"summary": analyze.delta_summary(per), "traces": per},
        "drift": drift,
        "changed": changed(per, drift),
        "timing_s": {"tap": round(elapsed, 1)},
    }
    if bf16:
        report["bf16"], report["timing_s"]["bf16"] = _run_bf16(
            ctx, spec, state, files, run_dir
        )
    if _stamps(files) != stamps:
        raise ScreenError("a candidate file changed while it was hashed or scored")
    report["timing_s"]["total"] = round(time.monotonic() - t0, 1)
    write_report(report, out)
    report["out"] = str(out)
    return report


KL_CHANGE_FLOOR = 1e-5


def changed(per: Json, drift: Json) -> Json:
    deltas = [d["max_abs_token_delta_logp"] for d in per.values()]
    max_dlogp = math.nan if not all(map(math.isfinite, deltas)) else max(deltas)
    kl = drift["all"]["kl_stock_cand"]["mean"]
    rkl = drift["all"]["kl_cand_stock"]["mean"]
    greedy = drift["all"]["greedy"]["exact_rate"]
    return {
        "changed": bool(
            not all(math.isfinite(x) for x in (max_dlogp, kl, rkl))
            or max_dlogp > 0
            or kl > KL_CHANGE_FLOOR
            or rkl > KL_CHANGE_FLOOR
            or greedy < 1.0
        ),
        "rule": (
            f"any trace log-prob moved, pooled KL above {KL_CHANGE_FLOOR:g} "
            "in either direction or not finite, or a greedy continuation differs"
        ),
        "max_abs_token_delta_logp": max_dlogp,
        "pooled_kl_stock_cand": kl,
        "pooled_kl_cand_stock": rkl,
        "greedy_exact_rate": greedy,
    }
