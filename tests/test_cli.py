"""The command line, with the speech model replaced by a stand-in."""
import json
import sys

import pytest

pytest.importorskip("torch")

import numpy as np

from nassakh import __main__, transcribe


class FakeModel:
    def transcribe(self, audio, **kwargs):
        return {"segments": [{"start": 0.0, "end": 2.5, "text": "مرحبا بكم"}], "language": "ar"}

    def shutdown(self):
        pass


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.setattr(transcribe, "load_model", lambda *a, **k: FakeModel())
    monkeypatch.setattr(transcribe, "load_audio", lambda path: np.zeros(16000, dtype=np.float32))

    def _run(*options):
        monkeypatch.setattr(
            sys, "argv", ["nassakh", "talk.wav", "--device", "cpu", "-o", str(tmp_path), *options]
        )
        __main__.cli()
        return tmp_path

    return _run


def test_no_align_writes_every_format(run):
    out = run("--no_align")
    assert "00:00:00,000 --> 00:00:02,500\nمرحبا بكم" in (out / "talk.srt").read_text(encoding="utf-8")
    assert json.loads((out / "talk.json").read_text(encoding="utf-8"))["segments"][0]["text"] == "مرحبا بكم"
    assert {p.suffix for p in out.iterdir()} >= {".srt", ".vtt", ".txt", ".tsv", ".json"}


@pytest.mark.parametrize(
    "option", [("--max_line_width", "30"), ("--max_line_count", "1"), ("--highlight_words", "True")]
)
def test_no_align_rejects_word_options_you_set(run, option, capsys):
    with pytest.raises(SystemExit):
        run("--no_align", *option)
    assert "not possible with --no_align" in capsys.readouterr().err
