"""Tests for the guitarz companion: the beat map and the stem audio.

guitarz plays a stem in time with the tab. The tab runs at one steady
tempo (the sheet), the recording does not, so guitarz needs the real time
of every sheet beat: ``<song>.sync.json``. The stems go beside it as MP3
files in ``<song>.stems/``, small enough to stream to an iPad over Wi-Fi.
"""

# ruff: noqa: F811  (pytest fixtures shadow their imported names)
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
from test_midicvt_cli import fake_song  # noqa: F401  (shared fixture)
from test_split_parts import BEATS as SP_BEATS
from test_split_parts import _guitar

import midicvt
import split_parts as sp

#: The real encoder, kept before the fake_song fixture swaps in a copy.
REAL_ENCODE_MP3 = midicvt.encode_mp3

# Real songs drift: these gaps speed up, then slow down.
GAPS = [0.50, 0.50, 0.48, 0.47, 0.46, 0.46, 0.47, 0.49, 0.50, 0.52, 0.52, 0.51]
BEATS = np.concatenate([[1.25], 1.25 + np.cumsum(GAPS)])


def test_beat_times_put_bar_2_on_the_first_downbeat() -> None:
    """Sheet beat 4 (bar 2, beat 1) is the first tracked beat; every tracked
    beat follows in order, one sheet beat each."""
    times = midicvt.beat_times(BEATS, len(BEATS) + 8)
    assert times[4] == pytest.approx(BEATS[0])
    assert times[4:4 + len(BEATS)] == pytest.approx(list(BEATS))


def test_beat_times_extend_both_ends_like_sheet_beat() -> None:
    """Before the first beat (the empty bar 1) and after the last one, the
    beats follow the edge tempo that ``sheet_beat`` uses: the median gap of
    the first or last 8 beats."""
    n = len(BEATS) + 8
    times = midicvt.beat_times(BEATS, n)
    first = float(np.median(np.diff(BEATS[:8])))
    last = float(np.median(np.diff(BEATS[-8:])))
    assert len(times) == n
    assert times[0] == pytest.approx(BEATS[0] - 4 * first)
    tail = n - 4 - len(BEATS)  # beats left after the 4 of bar 1 and the tracked ones
    assert times[-1] == pytest.approx(BEATS[-1] + tail * last)


def test_beat_times_invert_sheet_beat() -> None:
    """Every beat time maps back to its own sheet beat, so a cursor at sheet
    beat j and the audio at ``times[j]`` are the same moment."""
    times = midicvt.beat_times(BEATS, len(BEATS) + 8)
    for j, t in enumerate(times):
        assert midicvt.sheet_beat(t, BEATS) == pytest.approx(j)


@pytest.fixture
def no_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, Path]]:
    """Replace the MP3 encoder with a byte copy and record its calls.

    Args:
        monkeypatch: pytest's patch helper.

    Returns:
        The (source, destination) pairs the encoder was asked for.
    """
    calls: list[tuple[Path, Path]] = []

    def encode(src: Path, dest: Path) -> None:
        """Fake encoder: copy the bytes."""
        calls.append((Path(src), Path(dest)))
        shutil.copyfile(src, dest)

    monkeypatch.setattr(midicvt, "encode_mp3", encode)
    return calls


def test_cli_writes_the_companion(fake_song: Path,
                                   tmp_path: Path, no_ffmpeg) -> None:
    """A run writes ``<song>.sync.json`` (format 1, sheet tempo, a beat time
    for every sheet beat of the tab) and ``<song>.stems/`` with the whole
    song as mix.mp3 plus one MP3 per stem that was transcribed."""
    out = tmp_path / "out"
    assert midicvt.main([str(fake_song), "-o", str(out)]) == 0
    sync = json.loads((out / "Fake Song.sync.json").read_text())
    assert sync["version"] == 1
    assert sync["tempo"] == 120
    # Fake beats start at 0 s and are 0.5 s apart: bar 2 starts at 0 s.
    assert sync["beats"][4] == pytest.approx(0.0)
    assert sync["beats"][5] == pytest.approx(0.5)
    sheet_beats = 4 + 16  # empty bar + 16 tracked beats
    assert len(sync["beats"]) >= sheet_beats
    stems = sorted(p.name for p in (out / "Fake Song.stems").iterdir())
    assert stems == ["bass.mp3", "drums.mp3", "guitar.mp3", "mix.mp3"]


def test_cli_skips_silent_stems_in_the_companion(fake_song: Path, tmp_path: Path,
                                                 no_ffmpeg, monkeypatch) -> None:
    """A silent stem has nothing to play along with, so it gets no MP3."""
    monkeypatch.setattr(midicvt, "is_silent", lambda p, *a, **k: False)
    stems = {"guitar": fake_song, "bass": fake_song, "piano": tmp_path / "piano.wav"}
    monkeypatch.setattr(midicvt, "split_song", lambda *a, **k: stems)
    monkeypatch.setattr(midicvt, "is_silent", lambda p, *a, **k: Path(p).name == "piano.wav")
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out)])
    names = sorted(p.name for p in (out / "Fake Song.stems").iterdir())
    assert names == ["bass.mp3", "guitar.mp3", "mix.mp3"]


def test_cli_gps_copies_the_companion(fake_song: Path, tmp_path: Path, no_ffmpeg) -> None:
    """--gps puts the beat map and the stems beside the tab, where guitarz
    looks for them."""
    gps = tmp_path / "gps"
    midicvt.main([str(fake_song), "-o", str(tmp_path / "out"), "--gps", str(gps)])
    assert (gps / "DropD" / "Fake Song.sync.json").is_file()
    assert (gps / "DropD" / "Fake Song.stems" / "guitar.mp3").is_file()


def test_cli_gp5_dir_copies_the_companion(fake_song: Path, tmp_path: Path, no_ffmpeg) -> None:
    """--gp5-dir copies the companion with the tab, too."""
    dest = tmp_path / "tabs"
    midicvt.main([str(fake_song), "-o", str(tmp_path / "out"), "--gp5-dir", str(dest)])
    assert (dest / "Fake Song.sync.json").is_file()
    assert (dest / "Fake Song.stems" / "mix.mp3").is_file()


def test_cli_no_companion(fake_song: Path, tmp_path: Path, no_ffmpeg) -> None:
    """--no-companion writes and copies neither part, and encodes nothing."""
    out = tmp_path / "out"
    gps = tmp_path / "gps"
    midicvt.main([str(fake_song), "-o", str(out), "--gps", str(gps), "--no-companion"])
    assert not (out / "Fake Song.sync.json").exists()
    assert not (out / "Fake Song.stems").exists()
    assert not (gps / "DropD" / "Fake Song.sync.json").exists()
    assert no_ffmpeg == []


def test_cli_reuses_up_to_date_mp3s(fake_song: Path, tmp_path: Path, no_ffmpeg) -> None:
    """A second run does not encode again an MP3 that is newer than its
    source: encoding every stem takes time, and the stems rarely change."""
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out)])
    first = len(no_ffmpeg)
    midicvt.main([str(fake_song), "-o", str(out)])
    assert first == 4
    assert len(no_ffmpeg) == first


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_encode_mp3_writes_an_mp3(fake_song: Path, tmp_path: Path) -> None:
    """The real encoder turns a WAV into an MP3 file (an ID3 tag or an MPEG
    frame sync at the start)."""
    dest = tmp_path / "x.mp3"
    REAL_ENCODE_MP3(fake_song, dest)
    head = dest.read_bytes()[:3]
    assert head == b"ID3" or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")


def test_split_parts_gps_copies_the_companion(tmp_path: Path, monkeypatch) -> None:
    """split_parts --gps copies the companion with the new tab: the beats
    did not change, so the old beat map and stems still fit."""
    monkeypatch.setattr(midicvt, "track_beats", lambda *a, **k: (120.0, SP_BEATS))
    d = tmp_path / "Song"
    (d / "midi").mkdir(parents=True)
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    pm.instruments = [_guitar()]
    pm.write(str(d / "Song.mid"))
    (d / "Song.sync.json").write_text('{"version": 1, "tempo": 120, "beats": []}')
    (d / "Song.stems").mkdir()
    (d / "Song.stems" / "guitar.mp3").write_bytes(b"ID3")
    gps = tmp_path / "gps"
    assert sp.main([str(d), "--song", "fake.mp3", "--bars", "3-4", "--gps", str(gps)]) == 0
    assert (gps / "Standard" / "Song.sync.json").is_file()
    assert (gps / "Standard" / "Song.stems" / "guitar.mp3").is_file()
