"""BM25 vs dense vs hybrid, scored separately on verbatim and paraphrased questions.

WHY SPLIT BY STYLE. v1's gold labels were built by substring-matching answer text back
to docs, and its questions were written from that same text - so question-to-doc
vocabulary overlap was high BY CONSTRUCTION (measured on v2: 0.896 verbatim vs 0.686
paraphrase). Any lexical retriever scores inflated on such a set. v2 asks every fact
TWICE, once in the document's terminology and once in a practitioner's words, which
turns that confound into a measurable contrast.

It matters. BM25's recall@1 falls 72.7% -> 38.2% between the two styles; dense falls
58.7% -> 49.1%. The "BM25 beats embeddings" reading of v1 was substantially an artifact
of how v1 was built. Neither retriever dominates: BM25 wins when the vocabulary matches,
dense wins when it does not, and RRF fusion wins at the depth the RLM actually reads
(top ~19; it reads a mean of 14.3 docs per ask).

TWO BUGS THIS SCRIPT EXISTS TO NOT REPEAT:
  1. RRF over TRUNCATED rankings. With k=60 and 30-long lists, "present in both lists"
     swamps rank entirely and the fused top-1 becomes a doc neither retriever ranked
     highly (measured: recall@1 collapsed to 10%). RRF assumes full rankings.
  2. RRF over UN-DEDUPED rankings. /category ranks doc PARTS (002.1, 002.2, ...), so
     mapping to base ids leaves a many-part doc appearing many times - and RRF then sums
     one reciprocal-rank term PER PART. The 542k-char taxonomy doc, split into many
     parts, buries everything else (recall@1 4.7%). Dedupe to best-rank-per-doc before
     fusing.

Prereqs: librarian on :8800 (BM25), bge-m3 embed server on :8084, and a corpus embedding
cache at /tmp/bge_corpus_cache.npz.

Usage: python -m model_lab.eval.retrieval_bakeoff --asks ASKS.json
"""

import argparse
import json
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

LIBRARIAN = "http://127.0.0.1:8800"
EMBED = "http://127.0.0.1:8084/v1/embeddings"
CACHE = Path("/tmp/bge_corpus_cache.npz")
DEPTHS = (1, 8, 19)
RRF_K = 60  # stock; deliberately not tuned against this eval set


def dedupe(seq: Iterable[str]) -> list[str]:
    """Base doc ids, best rank first. See bug 2 in the module docstring."""
    seen: set[str]
    out: list[str]
    seen, out = set(), []
    for d in seq:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def bm25_rank(question: str, limit: int = 200) -> list[str]:
    url = f"{LIBRARIAN}/category?q={urllib.parse.quote(question)}&limit={limit}"
    with urllib.request.urlopen(url, timeout=90) as r:
        return dedupe(str(x["id"]).split(".")[0] for x in json.loads(r.read()))


def embed(text: str) -> list[float]:
    body = json.dumps({"input": text, "model": "bge-m3"}).encode()
    req = urllib.request.Request(EMBED, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return cast(list[float], json.loads(r.read())["data"][0]["embedding"])


def dense_rank(
    question: str, mat: npt.NDArray[np.float32], owners: npt.NDArray[Any]
) -> list[str]:
    v = np.array(embed(question), dtype=np.float32)
    v /= np.linalg.norm(v) + 1e-9
    return dedupe(str(owners[i]) for i in np.argsort(-(mat @ v)))


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    score: dict[str, float] = {}
    for r in rankings:
        for i, d in enumerate(r):
            score[d] = score.get(d, 0.0) + 1.0 / (k + i + 1)
    return [d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asks", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if not CACHE.exists():
        raise SystemExit(
            f"{CACHE} missing - build the bge-m3 corpus embedding cache first"
        )
    z = np.load(CACHE, allow_pickle=True)
    mat, owners = z["mat"], z["owners"]

    asks = [a for a in json.loads(Path(args.asks).read_text()) if a["covered"]]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        bm = list(ex.map(lambda a: bm25_rank(a["question"]), asks))
        dn = list(ex.map(lambda a: dense_rank(a["question"], mat, owners), asks))

    print(
        f"{'style':>11} {'retriever':>11}  " + "  ".join(f"recall@{k}" for k in DEPTHS)
    )
    for style in ("verbatim", "paraphrase"):
        idx = [i for i, a in enumerate(asks) if a.get("style", "verbatim") == style]
        if not idx:
            continue
        arms: tuple[tuple[str, Callable[[int], list[str]]], ...] = (
            ("BM25", lambda i: bm[i]),
            ("dense", lambda i: dn[i]),
            ("HYBRID rrf", lambda i: rrf([bm[i], dn[i]])),
        )
        for name, rank_of in arms:
            cells = []
            for k in DEPTHS:
                hit = sum(
                    1 for i in idx if set(asks[i]["gold_ids"]) <= set(rank_of(i)[:k])
                )
                cells.append(f"{100 * hit / len(idx):8.1f}%")
            print(f"{style:>11} {name:>11}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
