from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path.home() / ".cache/weights-lab/tier1"
ENV_DIR = Path(__file__).with_name("env")
PYTHON = "3.12"
UV = shutil.which("uv") or str(Path.home() / ".local/bin/uv")


class EnvError(RuntimeError):
    pass


@dataclass(frozen=True)
class HarnessEnv:
    name: str
    lock: Path
    packages: tuple[tuple[str, str], ...]

    @property
    def venv(self) -> Path:
        return ROOT / f"venv-{self.name}-{self.lock_sha256()[:12]}"

    @property
    def python(self) -> Path:
        return self.venv / "bin/python"

    def lock_sha256(self) -> str:
        return hashlib.sha256(self.lock.read_bytes()).hexdigest()

    def build(self) -> Path:
        if self.python.exists():
            return self.venv
        tmp = self.venv.with_name(self.venv.name + ".partial")
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run([UV, "venv", "-q", "--python", PYTHON, str(tmp)], check=True)
        subprocess.run(
            [
                UV,
                "pip",
                "sync",
                "-q",
                "--require-hashes",
                "--python",
                str(tmp / "bin/python"),
                str(self.lock),
            ],
            check=True,
        )
        tmp.rename(self.venv)
        return self.venv

    def versions(self) -> dict[str, str]:
        if not self.python.exists():
            raise EnvError(
                f"{self.name}: no venv at {self.venv}; run `python -m "
                "model_lab.weights_lab.tier1 env`"
            )
        code = (
            "import importlib.metadata as m, json, sys; "
            "print(json.dumps({p: m.version(p) for p in sys.argv[1:]}))"
        )
        out = subprocess.run(
            [str(self.python), "-I", "-c", code, *(p for p, _ in self.packages)],
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        found: dict[str, str] = json.loads(out.stdout)
        bad = {p: (v, found.get(p)) for p, v in self.packages if found.get(p) != v}
        if bad:
            raise EnvError(f"{self.name}: version mismatch {bad}")
        return found


EVALSCOPE = HarnessEnv(
    "evalscope",
    ENV_DIR / "evalscope.lock",
    (("evalscope", "1.15.1"), ("bfcl-eval", "2026.3.23")),
)
LMEVAL = HarnessEnv("lmeval", ENV_DIR / "lmeval.lock", (("lm-eval", "0.4.13"),))
ENVS = {e.name: e for e in (EVALSCOPE, LMEVAL)}


@dataclass(frozen=True)
class GitCheckout:
    name: str
    url: str
    commit: str

    @property
    def path(self) -> Path:
        return ROOT / "src" / f"{self.name}-{self.commit[:12]}"

    def ensure(self) -> Path:
        if not (self.path / ".git").exists():
            tmp = self.path.with_name(self.path.name + ".partial")
            shutil.rmtree(tmp, ignore_errors=True)
            subprocess.run(
                ["git", "clone", "-q", "--no-checkout", self.url, str(tmp)], check=True
            )
            subprocess.run(
                ["git", "-C", str(tmp), "checkout", "-q", "--detach", self.commit],
                check=True,
            )
            tmp.rename(self.path)
        return self.verify()

    def verify(self) -> Path:
        head = subprocess.run(
            ["git", "-C", str(self.path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = subprocess.run(
            [
                "git",
                "-C",
                str(self.path),
                "status",
                "--porcelain",
                "--untracked-files=no",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if head != self.commit or dirty:
            raise EnvError(
                f"{self.path}: at {head}, dirty={bool(dirty)}, want {self.commit}"
            )
        return self.path


IFBENCH = GitCheckout(
    "ifbench",
    "https://github.com/allenai/IFBench.git",
    "36e538d6c7fd293a810c662db36f2e359f87855d",
)


NLTK_DIR = ROOT / "nltk-data"
NLTK_PACKAGES = {
    "punkt": (
        "tokenizers/punkt.zip",
        "51c3078994aeaf650bfc8e028be4fb42b4a0d177d41c012b6a983979653660ec",
    ),
    "punkt_tab": (
        "tokenizers/punkt_tab.zip",
        "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106",
    ),
    "stopwords": (
        "corpora/stopwords.zip",
        "48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b",
    ),
    "averaged_perceptron_tagger_eng": (
        "taggers/averaged_perceptron_tagger_eng.zip",
        "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b",
    ),
}


def nltk_data() -> Path:
    missing = [
        name
        for name, (rel, _) in NLTK_PACKAGES.items()
        if not (NLTK_DIR / rel).exists()
    ]
    if missing:
        NLTK_DIR.mkdir(parents=True, exist_ok=True)
        NLTK_DIR.chmod(0o755)
        code = (
            "import nltk, sys; "
            "[nltk.download(p, download_dir=sys.argv[1], quiet=True, "
            "raise_on_error=True) for p in sys.argv[2:]]"
        )
        subprocess.run(
            [str(EVALSCOPE.python), "-I", "-c", code, str(NLTK_DIR), *missing],
            check=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
    for name, (rel, sha) in NLTK_PACKAGES.items():
        digest = hashlib.sha256((NLTK_DIR / rel).read_bytes()).hexdigest()
        if digest != sha:
            raise EnvError(f"nltk {name}: sha256 {digest}, pinned {sha}")
    return NLTK_DIR
