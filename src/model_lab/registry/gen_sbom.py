#!/usr/bin/env python3
"""Generate an SPDX-3.0-flavored AI-BOM for a registered model version.

Reads models/<model>/<version>/manifest.yaml and emits sbom.spdx.json next to it:
the model as an AI package, its base model + training data + each weight artifact as
packages, with provenance relationships. Weight hashing is OFF by default (the shards
are tens of GB); pass --hash-weights to include sha256 (slow). Small files (cards,
configs) are always hashed.

Usage: src/model_lab/registry/gen_sbom.py gnosis-medpolicy v0.3 [--hash-weights]
"""

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path.cwd()
MODELS = ROOT / "models"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expand(p: str) -> Path:
    return Path(os.path.expanduser(p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("version")
    ap.add_argument(
        "--hash-weights", action="store_true", help="sha256 the (huge) weight files too"
    )
    ap.add_argument("--created", default=None, help="RFC3339 timestamp (default: now)")
    a = ap.parse_args()

    vdir = MODELS / a.model / a.version
    man = yaml.safe_load((vdir / "manifest.yaml").read_text())
    created = a.created or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    spdxid = f"SPDXRef-{a.model}-{a.version}"

    packages = [
        {
            "SPDXID": spdxid,
            "name": f"{a.model}-{a.version}",
            "primaryPackagePurpose": "AI",
            "downloadLocation": f"https://huggingface.co/{man['hf']['repo']}/tree/{man['hf']['tag']}",
            "licenseDeclared": man.get("license", "NOASSERTION"),
            "versionInfo": a.version,
        }
    ]
    relationships = []

    # base model + training data provenance
    base = man.get("lineage", {}).get("base_model")
    if base:
        packages.append(
            {
                "SPDXID": "SPDXRef-base",
                "name": base,
                "downloadLocation": f"https://huggingface.co/{base}",
                "primaryPackagePurpose": "AI",
            }
        )
        relationships.append(
            {
                "spdxElementId": spdxid,
                "relationshipType": "DESCENDANT_OF",
                "relatedSpdxElement": "SPDXRef-base",
            }
        )
    td = (man.get("training_data") or {}).get("dpo_pairs")
    if td:
        packages.append(
            {"SPDXID": "SPDXRef-traindata", "name": td, "primaryPackagePurpose": "DATA"}
        )
        relationships.append(
            {
                "spdxElementId": spdxid,
                "relationshipType": "GENERATED_FROM",
                "relatedSpdxElement": "SPDXRef-traindata",
            }
        )

    # artifacts (weights) + small files
    files = []
    for key, art in (man.get("artifacts") or {}).items():
        loc = expand(art["local"])
        checksums = []
        if loc.is_file():
            if a.hash_weights:
                checksums = [{"algorithm": "SHA256", "checksumValue": sha256(loc)}]
            size = loc.stat().st_size
        elif loc.is_dir():
            size = sum(f.stat().st_size for f in loc.rglob("*") if f.is_file())
            if a.hash_weights:
                for f in sorted(loc.rglob("*")):
                    if f.is_file():
                        files.append(
                            {
                                "SPDXID": f"SPDXRef-file-{key}-{f.name}",
                                "fileName": str(f.relative_to(loc)),
                                "checksums": [
                                    {"algorithm": "SHA256", "checksumValue": sha256(f)}
                                ],
                            }
                        )
        else:
            size = None
        pkg: dict[str, Any] = {
            "SPDXID": f"SPDXRef-artifact-{key}",
            "name": f"{a.model}-{a.version}:{key}",
            "primaryPackagePurpose": "AI",
            "comment": (
                f"format={art.get('format', '')} hf_path={art.get('hf_path', '')}/"
            ),
        }
        if size is not None:
            pkg["comment"] += f" bytes={size}"
        if checksums:
            pkg["checksums"] = checksums
        packages.append(pkg)
        relationships.append(
            {
                "spdxElementId": f"SPDXRef-artifact-{key}",
                "relationshipType": "VARIANT_OF",
                "relatedSpdxElement": spdxid,
            }
        )

    doc = {
        "spdxVersion": "SPDX-3.0",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"{a.model}-{a.version}-AIBOM",
        "documentNamespace": (
            f"https://huggingface.co/{man['hf']['repo']}/spdx/{a.version}"
        ),
        "creationInfo": {
            "created": created,
            "creators": ["Tool: model-lab/src/model_lab/registry/gen_sbom.py"],
            "comment": (
                "AI-BOM (SPDX 3.0 AI profile flavor). "
                "Run with --hash-weights for full integrity hashes."
            ),
        },
        "profileConformance": ["core", "software", "ai", "dataset"],
        "packages": packages,
        "files": files,
        "relationships": relationships,
    }
    out = vdir / "sbom.spdx.json"
    out.write_text(json.dumps(doc, indent=2))
    print(
        f"wrote {out}  ({len(packages)} packages, {len(files)} files, "
        f"hash_weights={a.hash_weights})"
    )


if __name__ == "__main__":
    main()
