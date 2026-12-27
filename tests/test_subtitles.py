import pytest

pytest.importorskip("torch")

from nassakh.utils import get_writer

OPTIONS = {"max_line_width": 42, "max_line_count": 2, "highlight_words": False}


def segment(start, text, speaker=None):
    words = [{"word": w, "start": start + i * 0.2, "end": start + i * 0.2 + 0.1} for i, w in enumerate(text.split())]
    labelled = {"speaker": speaker} if speaker else {}
    return {"start": start, "end": words[-1]["end"], "text": text, "words": words, **labelled}


def cues(tmp_path, *segments):
    get_writer("srt", str(tmp_path))({"segments": list(segments), "language": "en"}, "talk.wav", OPTIONS)
    blocks = (tmp_path / "talk.srt").read_text(encoding="utf-8").strip().split("\n\n")
    return [block.split("\n", 2)[2] for block in blocks]


def test_a_new_speaker_starts_a_new_subtitle(tmp_path):
    assert cues(
        tmp_path,
        segment(0, "This is Diane.", "SPEAKER_00"),
        segment(1, "And I'm Sheila.", "SPEAKER_01"),
        segment(2, "From Chicago.", "SPEAKER_01"),
    ) == ["[SPEAKER_00]: This is Diane.", "[SPEAKER_01]: And I'm Sheila. From Chicago."]


def test_sentences_still_share_a_subtitle_without_speakers(tmp_path):
    assert cues(tmp_path, segment(0, "This is Diane."), segment(1, "And I'm Sheila.")) == [
        "This is Diane. And I'm Sheila."
    ]
