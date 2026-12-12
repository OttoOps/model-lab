"""Build corpus-NIAH tasks: a needle (a code's label) buried in an OFFLOADED
multi-doc corpus, reproducing the librarian failure mode (kb-librarian ADR-0005).

Unlike the KB task builder (one in-context `context` string the orchestrator greps),
each task here carries a CORPUS = {manifest, docs}: filler docs plus one oversized
"code set" doc split into dotted parts (152.1, 152.2, ...). The part summaries are
DELIBERATELY non-indicative (they describe only the first rows, never the needle),
so summary-based triage cannot locate the needle - the model must drive find()/grep
across doc bodies, exactly as the real NUCC failure required.

Discriminator = WITHHOLD THE PAIRING: the question gives only the CODE and asks for
its LABEL, which is SYNTHETIC (novel, absent from the question and every filler doc).
So a correct label can only come from retrieving the source row; a rubber-stamp or
confabulation is provably wrong, and the answer is never derivable from the prompt.

Scored by corpus_niah.score_outcome (3-way + grounding flag), not grading.py alone.
"""

import json
import random
import zlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

TASKS_DIR = Path("tasks")
EVAL_TASKS_DIR = Path("eval_tasks")

# Vocab for synthesizing novel, unguessable LABELs (never real NUCC names).
_ADJ = [
    "Pediatric",
    "Geriatric",
    "Forensic",
    "Ambulatory",
    "Integrative",
    "Nocturnal",
    "Marine",
    "Alpine",
    "Quantum",
    "Ceramic",
    "Equine",
    "Subterranean",
    "Hyperbaric",
    "Cryogenic",
    "Botanical",
    "Nautical",
    "Volcanic",
    "Arctic",
    "Lunar",
    "Tropical",
]
_NOUN = [
    "Counselor",
    "Technologist",
    "Practitioner",
    "Therapist",
    "Specialist",
    "Analyst",
    "Coordinator",
    "Navigator",
    "Auditor",
    "Liaison",
    "Steward",
    "Examiner",
]
# A clinical-focus middle word so labels read as natural classifications
# ("Pediatric Respiratory Counselor") AND the adj x domain x noun product
# (20 x 16 x 12 = 3840) far exceeds n_rows, giving uniqueness with no synthetic
# discriminator token the model would rationally strip (the old "Unit-XX" artifact).
_DOMAIN = [
    "Respiratory",
    "Cardiac",
    "Renal",
    "Neurological",
    "Orthopedic",
    "Oncology",
    "Pulmonary",
    "Vascular",
    "Endocrine",
    "Hepatic",
    "Dermatologic",
    "Hematology",
    "Urologic",
    "Gastroenterology",
    "Immunology",
    "Rheumatology",
]
_GROUPINGS = [
    "Behavioral Health Providers",
    "Other Service Providers",
    "Allied Health Providers",
    "Respiratory & Rehabilitative Providers",
    "Nursing Service Providers",
    "Technologist Providers",
]
# Definition clauses (mirror the long NUCC definitions so the code set is large
# enough that reading every part overflows the window -> find() is required).
_DEFN_CLAUSES = [
    "performs assessment, treatment planning, and care coordination within scope",
    "maintains documentation sufficient to support medical necessity "
    "for each encounter",
    "operates under written supervisory agreements where required by state law",
    "is reimbursed under the applicable fee schedule subject to payer policy",
    "completes continuing education to retain certification and network participation",
    "may render services in inpatient, outpatient, and telehealth settings "
    "as credentialed",
    "coordinates with the interdisciplinary team to optimize member outcomes",
    "adheres to utilization-management and prior-authorization requirements",
]
# Filler prose so triage has decoys and the code is genuinely needle-in-haystack.
_FILLER_SENT = [
    "Claims submitted after the timely filing window are denied without appeal rights.",
    "Prior authorization is required for all non-emergent inpatient "
    "behavioral admissions.",
    "Coordination of benefits applies when the member carries secondary "
    "commercial coverage.",
    "Electronic remittance advice is delivered through the clearinghouse "
    "within five days.",
    "Place-of-service codes must match the rendering location on every "
    "professional claim.",
    "Supervisory cosignature requirements vary by state licensure and payer contract.",
    "Denial code CO-197 indicates absent or invalid precertification "
    "on the service line.",
    "Members may appeal an adverse determination within sixty days of the notice date.",
]


def _code(rng: random.Random) -> str:
    """A novel 10-char NUCC-shaped code (3 digits, letter, 4 chars, letter)."""
    L = "ABCDEFGHJKLMNPQRTUVWXY"
    return (
        f"{rng.randint(100, 999)}{rng.choice(L)}"
        f"{rng.randint(1000, 9999)}{rng.choice(L)}"
    )


def _filler_doc(rng: random.Random, n_sent: int) -> str:
    return "\n".join(rng.choice(_FILLER_SENT) for _ in range(n_sent))


def _code_row(code: str, grouping: str, label: str, defn: str) -> str:
    return f"| {code} | {grouping} | {label} | Individual | {defn} |"


def _build_codeset(
    rng: random.Random, n_rows: int
) -> tuple[list[str], list[tuple[str, str]]]:
    """Return (rows, [(code,label),...]) for a synthetic taxonomy table. Codes and
    labels are unique within the table BY CONSTRUCTION: labels are sampled WITHOUT
    REPLACEMENT from the natural adj x domain x noun product (3840 combos >> n_rows),
    so each label is a unique, natural-reading classification with no synthetic
    token."""
    combos = [f"{a} {d} {n}" for a in _ADJ for d in _DOMAIN for n in _NOUN]
    if n_rows > len(combos):
        raise ValueError(
            f"n_rows={n_rows} exceeds the {len(combos)} unique label combos"
        )
    labels = rng.sample(combos, n_rows)
    rows, pairs, seen_codes = [], [], set()
    for label in labels:
        code = _code(rng)
        while code in seen_codes:
            code = _code(rng)
        seen_codes.add(code)
        grouping = rng.choice(_GROUPINGS)
        clauses = rng.sample(_DEFN_CLAUSES, k=4)
        defn = (
            f"A {label.lower()} in the {grouping.lower()} grouping "
            + "; ".join(clauses)
            + "."
        )
        rows.append(_code_row(code, grouping, label, defn))
        pairs.append((code, label))
    return rows, pairs


def _split[T](rows: list[T], n_parts: int) -> list[list[T]]:
    """Split row list into n_parts contiguous chunks (>=1 row each where possible)."""
    n_parts = max(1, min(n_parts, len(rows)))
    size = len(rows) // n_parts
    parts, i = [], 0
    for p in range(n_parts):
        end = len(rows) if p == n_parts - 1 else i + size
        parts.append(rows[i:end])
        i = end
    return parts


def _assemble(
    rng: random.Random,
    records: list[dict[str, Any]],
    *,
    task_id: str,
    title: str,
    header: str,
    summary_topic: str,
    answer_name: str,
    n_parts: int,
    n_filler: int,
) -> dict[str, Any]:
    """Shared corpus assembly: split records into dotted parts with NON-INDICATIVE
    summaries, plant the needle in a middle part, add filler decoys, and pose the
    withheld-pairing query. `records` are {code, label, row}; `row` is the rendered
    table line, `label` the withheld answer."""
    parts = _split(records, n_parts)
    needle_part_idx = rng.randint(1, len(parts) - 2) if len(parts) >= 3 else 0
    needle = rng.choice(parts[needle_part_idx])
    base = "300"
    part_ids = [f"{base}.{n}" for n in range(1, len(parts) + 1)]
    companions = ", ".join(part_ids)
    manifest, docs = [], {}
    for n, (pid, precs) in enumerate(zip(part_ids, parts, strict=False), 1):
        body = header + "\n".join(r["row"] for r in precs)
        summary = (
            f"{summary_topic} [Part {n} of {len(parts)}. "
            f"Companion parts: {companions}.]"
        )
        manifest.append(
            {
                "id": pid,
                "title": f"{title} (part {n}/{len(parts)})",
                "summary": summary,
                "char_count": len(body),
            }
        )
        docs[pid] = body
    for f in range(n_filler):
        fid = f"{100 + f:03d}"
        body = _filler_doc(rng, n_sent=rng.randint(20, 60))
        manifest.append(
            {
                "id": fid,
                "title": f"Billing Operations Note {fid}",
                "summary": "Payer billing operations: filing limits, COB, "
                "remittance, prior authorization.",
                "char_count": len(body),
            }
        )
        docs[fid] = body
    return {
        "id": task_id,
        "type": "corpus_niah",
        "query": (
            f"In {title}, what is the official {answer_name} for code "
            f"{needle['code']}? Answer with the {answer_name} only."
        ),
        "corpus": {"manifest": manifest, "docs": docs},
        "expected_answer": needle["label"],
        "needle": {
            "code": needle["code"],
            "part_id": part_ids[needle_part_idx],
            "label": needle["label"],
        },
    }


_SYNTH_HEADER = (
    "# Health Care Provider Taxonomy Code Set\n\n"
    "| Code | Grouping | Classification | Type | Definition |\n"
    "| --- | --- | --- | --- | --- |\n"
)


def make_corpus_niah(
    count: int,
    seed: int,
    *,
    id_prefix: str = "corpus_niah",
    n_filler: int = 8,
    n_rows: int = 900,
    n_parts: int = 12,
) -> list[dict[str, Any]]:
    """Synthetic bulk: a synthetic code whose synthetic LABEL lives in one part of a
    split code-set doc, queried with the pairing withheld."""
    rng = random.Random(seed)
    tasks = []
    for i in range(count):
        rows, pairs = _build_codeset(rng, n_rows)
        records = [
            {"code": c, "label": label, "row": r}
            for r, (c, label) in zip(rows, pairs, strict=False)
        ]
        tasks.append(
            _assemble(
                rng,
                records,
                task_id=f"{id_prefix}_{i:03d}",
                title="the NUCC Taxonomy Code Set",
                header=_SYNTH_HEADER,
                summary_topic="Machine-readable list of provider taxonomy codes "
                "by grouping and classification.",
                answer_name="classification",
                n_parts=n_parts,
                n_filler=n_filler,
            )
        )
    return tasks


def make_corpus_niah_from_pool(
    pool: list[tuple[str, str]],
    count: int,
    seed: int,
    *,
    id_prefix: str,
    title: str,
    answer_name: str = "description",
    n_rows: int = 900,
    n_parts: int = 12,
    n_filler: int = 8,
) -> list[dict[str, Any]]:
    """Real-slice bulk: build corpora from a pool of REAL (code, label) pairs (e.g.
    ICD-10-CM). Per task, sample n_rows distinct pairs into a split code set and plant
    one as the withheld-pairing needle. Same corpus structure as the synthetic path,
    so corpus_niah tools + scorer are unchanged."""
    rng = random.Random(seed)
    n_rows = min(n_rows, len(pool))
    header = "# Code Set\n\n| Code | Description |\n| --- | --- |\n"
    tasks = []
    for i in range(count):
        sample = rng.sample(pool, n_rows)
        records = [
            {"code": c, "label": label, "row": f"| {c} | {label} |"}
            for c, label in sample
        ]
        tasks.append(
            _assemble(
                rng,
                records,
                task_id=f"{id_prefix}_{i:03d}",
                title=title,
                header=header,
                summary_topic="Machine-readable code set listing codes "
                "and descriptions.",
                answer_name=answer_name,
                n_parts=n_parts,
                n_filler=n_filler,
            )
        )
    return tasks


def _pick_col(cols: Iterable[str], candidates: Iterable[str]) -> str | None:
    """Case-insensitive first-match of candidate column names against actual columns.
    The live HF set ships capitalized 'Code'/'Description', so a lowercase-only match
    misses them; candidate order is the tie-break (first listed wins)."""
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def load_icd10_pairs(
    dataset: str = "Neural-Nook/icd10-codes-data",
    *,
    split: str = "train",
    code_cols: Iterable[str] = ("code", "icd10_code", "icd_code"),
    label_cols: Iterable[str] = (
        "description",
        "long_description",
        "desc",
        "name",
        "title",
    ),
    limit: int | None = None,
) -> list[tuple[str, str]]:
    """Load (code, label) pairs from a public ICD-10-CM HF dataset (public domain).
    Best-effort column detection. Requires `datasets` + network at generation time."""
    from datasets import load_dataset

    ds = load_dataset(dataset, split=split)
    code_col = _pick_col(ds.column_names, code_cols)
    label_col = _pick_col(ds.column_names, label_cols)
    if not code_col or not label_col:
        raise ValueError(
            f"could not find code/label columns in {sorted(ds.column_names)}"
        )
    seen, out = set(), []
    for r in ds:
        c = str(r.get(code_col) or "").strip()
        label = str(r.get(label_col) or "").strip()
        if c and label and c not in seen:
            seen.add(c)
            out.append((c, label))
            if limit and len(out) >= limit:
                break
    return out


def eval_needle_codes(paths: Iterable[str | Path]) -> set[str]:
    """Needle codes of existing eval sets (for train-slice exclusion). Fails loud on a
    missing file: silent skip would quietly break needle-disjointness."""
    codes = set()
    for p in paths:
        for t in json.loads(Path(p).read_text()):
            codes.add(t["needle"]["code"])
    return codes


def exclude_codes(
    pool: Iterable[tuple[str, str]], codes: set[str]
) -> list[tuple[str, str]]:
    return [(c, label) for c, label in pool if c not in codes]


def _write(out_dir: Path, name: str, tasks: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    with open(path, "w") as f:
        json.dump(tasks, f, indent=2)
    print(f"wrote {len(tasks)} -> {path}")


def main(
    train_count: int = 120,
    eval_count: int = 60,
    *,
    icd10: bool = False,
    icd10_count: int = 40,
    icd10_name: str = "icd10_niah",
    icd10_seed: int | None = None,
    icd10_only: bool = False,
    icd10_train: int = 0,
    icd10_train_name: str = "icd10train_niah",
) -> None:
    seed = zlib.crc32(b"corpus_niah")
    if not icd10_only:
        train = make_corpus_niah(train_count, seed=seed)
        eval_ = make_corpus_niah(
            eval_count, seed=seed + 1, id_prefix="corpus_niah_eval"
        )
        _write(TASKS_DIR, "corpus_niah", train)
        _write(EVAL_TASKS_DIR, "corpus_niah", eval_)
    if (icd10 or icd10_only) and icd10_count > 0:
        # Real public-domain ICD-10-CM realism/transfer slice (needs network).
        # ICD descriptions are ~1/4 the length of the synthetic definitions, so the
        # default 900 rows yields only ~0.35x the window (corpus FITS -> reading-all
        # never overflows -> find() not required, defeating the failure-mode setup).
        # 7000 rows restores ~1.8x window, matching the synthetic set's 1.75x.
        pool = load_icd10_pairs()
        print(f"icd10 pool: {len(pool)} codes")
        # Named 'icd10_niah' (NOT 'corpus_niah_icd10') so the synthetic '--tasks
        # corpus_niah' file-stem filter does not also sweep in this slice. The
        # benchmark --tasks filter is a SUBSTRING match on the file stem
        # (benchmark.load_tasks), so any alternate --icd10-name must not contain
        # an existing set's stem (nor be contained by one), e.g. 'icd10xl_niah'.
        slice_ = make_corpus_niah_from_pool(
            pool,
            icd10_count,
            seed=(seed + 2 if icd10_seed is None else icd10_seed),
            id_prefix=icd10_name,
            title="the ICD-10-CM code set",
            n_rows=7000,
        )
        _write(EVAL_TASKS_DIR, icd10_name, slice_)
    if icd10_train:
        # Real-ICD TRAINING slice (v0.5): lives in tasks/ (generation input, not eval).
        # Needle-disjoint from BOTH eval sets by pool exclusion; eval_needle_codes fails
        # loud if an eval file is missing rather than silently skipping the guarantee.
        pool = load_icd10_pairs()
        excl = eval_needle_codes(
            [EVAL_TASKS_DIR / "icd10_niah.json", EVAL_TASKS_DIR / "icd10xl_niah.json"]
        )
        pool = exclude_codes(pool, excl)
        print(
            f"icd10 TRAIN pool: {len(pool)} codes after excluding "
            f"{len(excl)} eval needles"
        )
        train_slice = make_corpus_niah_from_pool(
            pool,
            icd10_train,
            seed=zlib.crc32(icd10_train_name.encode()),
            id_prefix=icd10_train_name,
            title="the ICD-10-CM code set",
            n_rows=7000,
        )
        _write(TASKS_DIR, icd10_train_name, train_slice)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--icd10",
        action="store_true",
        help="also build the real ICD-10-CM realism slice from HF (needs network)",
    )
    ap.add_argument("--icd10-count", type=int, default=40)
    ap.add_argument(
        "--icd10-name",
        default="icd10_niah",
        help="output file stem AND task id prefix for the ICD slice; must not "
        "substring-collide with another task set's stem",
    )
    ap.add_argument(
        "--icd10-seed",
        type=int,
        default=None,
        help="RNG seed for the ICD slice (default: the canonical seed+2); pass a "
        "different value to make a DISJOINT set instead of a superset",
    )
    ap.add_argument(
        "--icd10-only",
        action="store_true",
        help="build ONLY the ICD slice(s); do not regenerate the synthetic "
        "corpus_niah train/eval files (safe while a benchmark is running)",
    )
    ap.add_argument(
        "--train-count",
        type=int,
        default=120,
        help="synthetic corpus_niah TRAIN task count (same canonical seed: "
        "growing the count keeps earlier tasks byte-identical)",
    )
    ap.add_argument(
        "--icd10-train",
        type=int,
        default=0,
        help="also build a real-ICD TRAINING slice of N tasks into tasks/, "
        "needle-disjoint from both eval sets",
    )
    ap.add_argument(
        "--icd10-train-name",
        default="icd10train_niah",
        help="stem + id prefix for the training slice; must not "
        "substring-collide with another task set's stem",
    )
    a = ap.parse_args()
    main(
        train_count=a.train_count,
        icd10=a.icd10,
        icd10_count=a.icd10_count,
        icd10_name=a.icd10_name,
        icd10_seed=a.icd10_seed,
        icd10_only=a.icd10_only,
        icd10_train=a.icd10_train,
        icd10_train_name=a.icd10_train_name,
    )
