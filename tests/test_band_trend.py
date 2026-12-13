import json
import runpy
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import numpy.typing as npt
import pytest

_BAND_TREND = Path(__file__).parents[1] / "experiments/voxcpm-pacelab/band_trend.py"
_SR = 48000


def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    wavs: dict[str, "npt.NDArray[np.float64]"],
) -> None:
    def read(path: Path) -> tuple["npt.NDArray[np.float64]", int]:
        return wavs[Path(path).name], _SR

    soundfile = ModuleType("soundfile")
    monkeypatch.setattr(soundfile, "read", read, raising=False)
    monkeypatch.setitem(sys.modules, "soundfile", soundfile)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", [str(_BAND_TREND), *(str(tmp_path / name) for name in wavs)]
    )
    runpy.run_path(str(_BAND_TREND))


def test_band_trend_skips_wav_shorter_than_nfft(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rng = np.random.default_rng(0)
    _run(
        monkeypatch,
        tmp_path,
        {
            "short.wav": rng.standard_normal(2047),
            "ok.wav": rng.standard_normal(_SR),
        },
    )

    out, err = capsys.readouterr()
    assert err == (
        f"skipping {tmp_path / 'short.wav'}: 2047 samples, shorter than NFFT=2048\n"
    )
    assert out.startswith("ok.wav ")
    assert "short.wav" not in out
    assert len(out.splitlines()) == 1
    rows = json.loads((tmp_path / "band_trend_last.json").read_text())
    assert [row["wav"] for row in rows] == [str(tmp_path / "ok.wav")]
    assert rows[0]["dur_s"] == 1.0


def test_band_trend_reports_wav_of_exactly_nfft(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _run(
        monkeypatch,
        tmp_path,
        {"edge.wav": np.random.default_rng(0).standard_normal(2048)},
    )

    out, err = capsys.readouterr()
    assert err == ""
    assert out.startswith("edge.wav ")
    rows = json.loads((tmp_path / "band_trend_last.json").read_text())
    assert [row["wav"] for row in rows] == [str(tmp_path / "edge.wav")]
