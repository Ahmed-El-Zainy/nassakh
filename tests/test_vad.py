"""Both speech detectors, run for real: their models come with the installed packages."""
from pathlib import Path

import pytest

pytest.importorskip("silero_vad")
pytest.importorskip("pyannote.audio")
librosa = pytest.importorskip("librosa")
torch = pytest.importorskip("torch")

SAMPLE = Path(__file__).parent.parent / "samples" / "saudi_business_03min.mp3"


def load_vad(method):
    if method == "silero":
        from nassakh.vads.silero import Silero

        return Silero(vad_onset=0.5, chunk_size=30)
    from nassakh.vads.pyannote import Pyannote

    return Pyannote(torch.device("cpu"), vad_onset=0.5, vad_offset=0.363, chunk_size=30)


@pytest.mark.parametrize("method", ["silero", "pyannote"])
def test_finds_the_speech_and_ignores_silence(method):
    if not SAMPLE.exists():
        pytest.skip("sample audio is only in the repository")
    speech, _ = librosa.load(SAMPLE, sr=16000, duration=40)
    audio = torch.cat([torch.zeros(16000 * 20), torch.from_numpy(speech)])
    vad = load_vad(method)
    found = vad({"waveform": vad.preprocess_audio(audio.numpy()), "sample_rate": 16000})
    chunks = vad.merge_chunks(found, 30, onset=0.5, offset=0.363)
    assert chunks[0]["start"] > 18
    assert sum(c["end"] - c["start"] for c in chunks) > 25
    assert all(c["end"] - c["start"] <= 31 for c in chunks)
