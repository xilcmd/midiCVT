"""Tests for turning dettato's output into the guitar stem's notes.

dettato itself (a GPU model) is not run here: its tracks are faked.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

import midicvt


def track(name: str, program: int, notes: list[tuple[float, float, int, int]],
          drum: bool = False) -> SimpleNamespace:
    """A fake dettato track: notes are rows of (start s, end s, pitch, velocity)."""
    return SimpleNamespace(name=name, program=program, is_drum=drum,
                           notes=np.array(notes, dtype=float).reshape(-1, 4))


def test_keeps_every_pitched_track_but_drums() -> None:
    """On a guitar stem, dettato names instruments only roughly (guitar
    notes also land in "piano" or "synth bass"; Demucs already took the
    real bass out), so every pitched track counts, but not drums."""
    tracks = [
        track("electric guitar", 26, [(1.0, 1.5, 64, 90)]),
        track("electric piano", 4, [(0.5, 0.9, 60, 70)]),
        track("synth bass", 38, [(0.2, 0.6, 38, 80)]),
        track("Drums", 0, [(0.0, 0.1, 36, 100)], drum=True),
    ]
    inst = midicvt.dettato_notes(tracks, "guitar")
    assert inst.name == "guitar"
    assert inst.program == midicvt.PITCHED["guitar"].program
    assert [(n.start, n.pitch, n.velocity) for n in inst.notes] == [(0.2, 38, 80), (0.5, 60, 70), (1.0, 64, 90)]


def test_drops_notes_outside_the_stem_range() -> None:
    """Notes outside the guitar's range (75-1400 Hz) are dropped, as Basic
    Pitch's min/max frequency does."""
    tracks = [track("electric guitar", 26, [(0.0, 0.5, 30, 90),   # 46 Hz
                                            (0.5, 1.0, 52, 90),   # E3
                                            (1.0, 1.5, 100, 90)])]  # 2.6 kHz
    inst = midicvt.dettato_notes(tracks, "guitar")
    assert [n.pitch for n in inst.notes] == [52]


def test_keeps_drop_d_low_d() -> None:
    """D2 (73 Hz) sits just under 75 Hz but is kept, as Basic Pitch's
    rounded range does: the auto tuning needs those notes to find Drop D."""
    tracks = [track("electric guitar", 26, [(0.0, 0.5, 38, 90), (0.5, 1.0, 37, 90)])]
    inst = midicvt.dettato_notes(tracks, "guitar")
    assert [n.pitch for n in inst.notes] == [38]


def test_velocity_is_clamped_to_midi_range() -> None:
    tracks = [track("electric guitar", 26, [(0.0, 0.5, 60, 0), (0.5, 1.0, 62, 140)])]
    inst = midicvt.dettato_notes(tracks, "guitar")
    assert [n.velocity for n in inst.notes] == [1, 127]
