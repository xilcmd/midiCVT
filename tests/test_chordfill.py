"""Tests for chordfill: rebuild power chords Basic Pitch heard only part of.

On distorted rhythm guitar, Basic Pitch finds the root (sometimes the
fifth) of a barre chord and loses the rest in the overtones. A chord model
(madmom) names the chord reliably. chordfill puts the two together: where
the rhythm guitar plays only the chord's root and fifth, it writes the
whole power chord (root, fifth, octave), as low as the tuning allows.
"""

from __future__ import annotations

import pretty_midi
import pytest

import chordfill as cf

DROP_D_LOW = 38   # open 6th string in Drop D
STANDARD_LOW = 40  # open 6th string in standard tuning


def _guitar(*groups: tuple[float, list[int]]) -> pretty_midi.Instrument:
    """Make a rhythm guitar track from (start, pitches) groups.

    Args:
        *groups: each a start time and the pitches that start then.

    Returns:
        The track; every note lasts 0.4 s at velocity 80.
    """
    inst = pretty_midi.Instrument(program=29, name="rhythm guitar")
    for t, pitches in groups:
        inst.notes += [pretty_midi.Note(80, p, t, t + 0.4) for p in pitches]
    return inst


def _pitches_at(inst: pretty_midi.Instrument, t: float) -> list[int]:
    """Return the sorted pitches of notes starting at time t.

    Args:
        inst: the track.
        t: start time in seconds.

    Returns:
        Sorted MIDI pitches.
    """
    return sorted(n.pitch for n in inst.notes if abs(n.start - t) < 1e-6)


# ------------------------------------------------------------ chord labels

@pytest.mark.parametrize(("label", "root"), [("D:maj", 2), ("A#:maj", 10),
                                             ("C:min", 0), ("F#:min", 6)])
def test_label_root(label: str, root: int) -> None:
    """madmom labels name the root first; the root is a pitch class
    (C = 0 ... B = 11)."""
    assert cf.label_root(label) == root


def test_label_root_no_chord() -> None:
    """"N" means no chord: nothing to fill."""
    assert cf.label_root("N") is None


# ----------------------------------------------------------------- filling

D_CHORD = [(0.0, 10.0, "D:maj")]


def test_fill_root_alone_becomes_drop_d_power_chord() -> None:
    """Weatherman's case: only D3 was heard over a D chord. In Drop D the
    power chord is D2-A2-D3, the three open low strings."""
    inst = _guitar((0.5, [50]))
    assert cf.fill_power_chords(inst, D_CHORD, DROP_D_LOW) == 2
    assert _pitches_at(inst, 0.5) == [38, 45, 50]


def test_fill_from_the_fifth() -> None:
    """Hearing only A2 (the fifth) over a D chord gives the same chord."""
    inst = _guitar((1.0, [45]))
    cf.fill_power_chords(inst, D_CHORD, DROP_D_LOW)
    assert _pitches_at(inst, 1.0) == [38, 45, 50]


def test_fill_other_root() -> None:
    """A#2 over an A# chord: A#2-F3-A#3 (6th string, fret 8 in Drop D)."""
    inst = _guitar((0.5, [46]))
    cf.fill_power_chords(inst, [(0.0, 2.0, "A#:maj")], DROP_D_LOW)
    assert _pitches_at(inst, 0.5) == [46, 53, 58]


def test_fill_respects_standard_tuning() -> None:
    """Standard tuning has no low D, so the D power chord is D3-A3-D4."""
    inst = _guitar((0.5, [50]))
    cf.fill_power_chords(inst, D_CHORD, STANDARD_LOW)
    assert _pitches_at(inst, 0.5) == [50, 57, 62]


def test_fill_keeps_timing_and_loudness() -> None:
    """Added notes start, end and sound like the heard note."""
    inst = _guitar((0.5, [50]))
    cf.fill_power_chords(inst, D_CHORD, DROP_D_LOW)
    assert {(n.start, n.end, n.velocity) for n in inst.notes} == {(0.5, 0.9, 80)}


def test_fill_groups_notes_that_start_together() -> None:
    """D3 and A2 struck 20 ms apart are one strum, so they make one
    chord, with no duplicate notes."""
    inst = _guitar((0.50, [50]), (0.52, [45]))
    cf.fill_power_chords(inst, D_CHORD, DROP_D_LOW)
    assert sorted(n.pitch for n in inst.notes) == [38, 45, 50]


def test_fill_leaves_other_notes_alone() -> None:
    """F#3 is not the root or the fifth of D: it is a melody note or a
    real chord tone, so the group is kept as heard."""
    inst = _guitar((0.5, [50, 54]))
    assert cf.fill_power_chords(inst, D_CHORD, DROP_D_LOW) == 0
    assert _pitches_at(inst, 0.5) == [50, 54]


def test_fill_leaves_full_chords_alone() -> None:
    """A group of 4 notes was heard as a chord already: no change."""
    inst = _guitar((0.5, [38, 45, 50, 57]))
    assert cf.fill_power_chords(inst, D_CHORD, DROP_D_LOW) == 0


def test_fill_needs_a_chord() -> None:
    """Where the chord model says "N" (no chord), nothing is added."""
    inst = _guitar((0.5, [50]))
    assert cf.fill_power_chords(inst, [(0.0, 10.0, "N")], DROP_D_LOW) == 0


def test_fill_leaves_high_notes_alone() -> None:
    """A D5 over a D chord is a lead or melody note, not a barre-chord
    root: power chords are only built from notes up to A3."""
    inst = _guitar((0.5, [74]))
    assert cf.fill_power_chords(inst, D_CHORD, DROP_D_LOW) == 0


def test_fill_uses_the_chord_at_that_time() -> None:
    """The chord changes from D to A#: each group uses its own chord."""
    inst = _guitar((0.5, [50]), (2.5, [46]))
    cf.fill_power_chords(inst, [(0.0, 2.0, "D:maj"), (2.0, 4.0, "A#:maj")], DROP_D_LOW)
    assert _pitches_at(inst, 0.5) == [38, 45, 50]
    assert _pitches_at(inst, 2.5) == [46, 53, 58]


# ------------------------------------------------------------ chord names

@pytest.mark.parametrize(("label", "name"), [("D:maj", "D5"), ("A#:maj", "A#5"),
                                             ("C:min", "C5"), ("F#:min", "F#5")])
def test_chord_name(label: str, name: str) -> None:
    """Rhythm guitar plays power chords (no third), so madmom's major or
    minor guess is dropped: every chord is named root + 5."""
    assert cf.chord_name(label) == name


def test_chord_name_no_chord() -> None:
    """"N" (no chord) has no name."""
    assert cf.chord_name("N") is None


def test_chord_changes_keep_only_changes() -> None:
    """A chord is named once where it starts. A repeat of the same chord
    (D major then D minor is one D5) and stretches of no chord add no name."""
    segments = [(0.0, 1.0, "N"), (1.0, 2.0, "D:maj"), (2.0, 3.0, "D:maj"),
                (3.0, 4.0, "N"), (4.0, 5.0, "D:maj"), (5.0, 6.0, "D:min"), (6.0, 7.0, "C:min")]
    assert cf.chord_changes(segments) == [(1.0, "D5"), (4.0, "D5"), (6.0, "C5")]
