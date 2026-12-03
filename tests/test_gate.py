"""Tests for the bleed gate: drop notes where the stem is really silent.

Demucs leaves faint traces of other instruments in every stem ("bleed"),
and Basic Pitch finds note shapes even at -80 dB, far below hearing. The
gate checks how loud the stem really is under each note and drops notes
that are far below the stem's own loud parts, or below an absolute floor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

import midicvt

SR = 22050


def _tone(seconds: float, db: float) -> np.ndarray:
    """Make a 110 Hz sine at a given level.

    Args:
        seconds: length.
        db: RMS level in dBFS (0 = full scale).

    Returns:
        The samples.
    """
    t = np.arange(int(seconds * SR)) / SR
    amp = 10 ** (db / 20) * np.sqrt(2)  # sine RMS is peak / sqrt(2)
    return (amp * np.sin(2 * np.pi * 110 * t)).astype(np.float32)


def _wav(tmp_path: Path, *parts: np.ndarray) -> Path:
    """Write parts one after another as a WAV file.

    Args:
        tmp_path: folder to write in.
        *parts: sample arrays.

    Returns:
        The file path.
    """
    path = tmp_path / "stem.wav"
    sf.write(path, np.concatenate(parts), SR)
    return path


def _inst(starts: list[float], drum: bool = False) -> pretty_midi.Instrument:
    """Make a track with one 0.4 s note at each start time.

    Args:
        starts: note start times in seconds.
        drum: make it a drum track.

    Returns:
        The track.
    """
    inst = pretty_midi.Instrument(program=33, is_drum=drum, name="bass")
    inst.notes = [pretty_midi.Note(80, 45, t, t + 0.4) for t in starts]
    return inst


def test_gate_drops_notes_in_silence(tmp_path: Path) -> None:
    """Two silent seconds then a loud tone: the note in the silence is
    bleed and goes; the note on the tone stays."""
    wav = _wav(tmp_path, np.zeros(2 * SR, dtype=np.float32), _tone(2, -10))
    inst = _inst([0.5, 2.5])
    assert midicvt.gate_notes(inst, wav) == 1
    assert [n.start for n in inst.notes] == [2.5]


def test_gate_keeps_soft_playing(tmp_path: Path) -> None:
    """A soft passage 20 dB under the loud part is real playing, not
    bleed: both notes stay."""
    wav = _wav(tmp_path, _tone(2, -6), _tone(2, -26))
    inst = _inst([0.5, 2.5])
    assert midicvt.gate_notes(inst, wav) == 0
    assert len(inst.notes) == 2


def test_gate_drops_a_stem_that_is_all_bleed(tmp_path: Path) -> None:
    """A stem that never rises above -75 dB has nothing real in it, even
    though its notes are near its own loudest level: the absolute floor
    drops them all."""
    wav = _wav(tmp_path, _tone(4, -75))
    inst = _inst([0.5, 2.5])
    assert midicvt.gate_notes(inst, wav) == 2
    assert inst.notes == []


def test_gate_settings_can_be_loosened(tmp_path: Path) -> None:
    """A wider gate (70 dB, floor -100 dB) keeps notes the default drops:
    the quiet part is 65 dB under the loud part."""
    wav = _wav(tmp_path, _tone(2, -75), _tone(2, -10))
    inst = _inst([0.5, 2.5])
    assert midicvt.gate_notes(inst, wav, rel_db=70, floor_db=-100) == 0


def test_gate_keeps_track_identity(tmp_path: Path) -> None:
    """Gating only removes notes: name, program and drum flag stay."""
    wav = _wav(tmp_path, _tone(2, -10))
    inst = _inst([0.5], drum=True)
    midicvt.gate_notes(inst, wav)
    assert (inst.name, inst.program, inst.is_drum) == ("bass", 33, True)


def test_gate_defaults() -> None:
    """The defaults are the ones measured on the Max Q album: real notes
    sit 0-20 dB under a stem's loud parts, bleed 50-70 dB under, so the
    gate is at 35 dB, with an absolute floor at -60 dBFS."""
    assert midicvt.GATE_REL_DB == 35
    assert midicvt.GATE_FLOOR_DB == -60
