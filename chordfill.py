"""Rebuild power chords that Basic Pitch heard only part of.

On distorted rhythm guitar, Basic Pitch reliably finds the root of a
barre chord (sometimes the fifth), but the other chord notes drown in the
distortion's overtones; lowering its thresholds only adds overtone noise.
A chord model (madmom's CNN chord recogniser, run in midicvt) names the
chord reliably, but it often cannot tell major from minor on these parts,
which is what a power chord (no third) sounds like.

So the two are combined: where a group of rhythm-guitar notes contains
only the current chord's root and fifth, the whole power chord is written
(root, fifth, octave), with the root as low as the tuning allows within
an octave of the heard note. In Drop D a D becomes D2-A2-D3, the three
open low strings. Anything else (other pitches, full chords, high notes,
"no chord") is left exactly as heard.

Limit: a single-note riff on the root and fifth inside a chord section is
filled too. ``midicvt --no-chord-fill`` turns this step off.
"""

from __future__ import annotations

import pretty_midi

#: Pitch classes of note names (C = 0 ... B = 11), sharps and flats.
_PITCH_CLASS = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4,
                "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9,
                "A#": 10, "Bb": 10, "B": 11}

#: Highest heard note that can be a power-chord root or fifth (E3). Barre
#: and power chords sit on the low strings; higher notes are melody.
MAX_ROOT = 52

#: Notes starting within this many seconds are one strum.
STRUM_SEC = 0.04

#: Groups with this many different pitches were heard as chords already.
FULL_CHORD = 4


def label_root(label: str) -> int | None:
    """Read the root pitch class from a madmom chord label.

    Args:
        label: e.g. "D:maj", "A#:min", or "N" for no chord.

    Returns:
        Pitch class 0-11, or None for "N" / "X" (no chord, unknown).
    """
    root = label.split(":")[0]
    return _PITCH_CLASS.get(root)


def chord_name(label: str) -> str | None:
    """Turn a madmom chord label into the power-chord name a tab shows.

    madmom's model names major or minor chords, but rhythm guitar plays
    power chords (root, fifth, octave: no third), so its major/minor
    guess flips back and forth on one chord. The root is the reliable
    part, so every chord is named root + "5", like the chords midiCVT
    writes.

    Args:
        label: e.g. "D:maj", "C:min", or "N" for no chord.

    Returns:
        "D5", "C5", ...; None for "N" / "X" (no chord, unknown).
    """
    if label_root(label) is None:
        return None
    return label.split(":")[0] + "5"


def chord_changes(segments: list[tuple[float, float, str]]) -> list[tuple[float, str]]:
    """List where each chord starts, for chord names on the tab.

    A chord gets one name where it starts; the same chord again right
    after it (the model often cuts one chord in two) adds no name. After a
    stretch of no chord, the chord is named again.

    Args:
        segments: (start, end, label) from the chord model, in order.

    Returns:
        (start time in seconds, name) pairs.
    """
    changes: list[tuple[float, str]] = []
    last: str | None = None
    for start, _, label in segments:
        name = chord_name(label)
        if name is not None and name != last:
            changes.append((start, name))
        last = name
    return changes


def _chord_at(segments: list[tuple[float, float, str]], t: float) -> str:
    """Find the chord label sounding at time t.

    Args:
        segments: (start, end, label) from the chord model, in order.
        t: time in seconds.

    Returns:
        The label, or "N" when no segment covers t.
    """
    for start, end, label in segments:
        if start <= t < end:
            return label
    return "N"


def _strums(notes: list[pretty_midi.Note]) -> list[list[pretty_midi.Note]]:
    """Group notes that start within :data:`STRUM_SEC` of the first one.

    Args:
        notes: the track's notes.

    Returns:
        Groups of notes, in time order.
    """
    groups: list[list[pretty_midi.Note]] = []
    for n in sorted(notes, key=lambda n: n.start):
        if groups and n.start - groups[-1][0].start <= STRUM_SEC:
            groups[-1].append(n)
        else:
            groups.append([n])
    return groups


def fill_power_chords(inst: pretty_midi.Instrument,
                      segments: list[tuple[float, float, str]],
                      low_string: int) -> int:
    """Complete power chords on a rhythm guitar track, in place.

    Each strum whose pitches are all the current chord's root or fifth,
    with fewer than :data:`FULL_CHORD` pitches and none above
    :data:`MAX_ROOT`, gets the missing notes of root-fifth-octave. The
    root is the lowest one at or above ``low_string`` and at most an
    octave under the lowest heard note. Added notes copy the strum's
    start, end and loudest velocity.

    Args:
        inst: the rhythm guitar track (real timing).
        segments: (start, end, label) chord segments from the chord model.
        low_string: MIDI pitch of the lowest open string (38 in Drop D,
            40 in standard tuning).

    Returns:
        How many notes were added.
    """
    added = 0
    for group in _strums(inst.notes):
        pitches = {n.pitch for n in group}
        low = min(pitches)
        if low > MAX_ROOT or len(pitches) >= FULL_CHORD:
            continue
        root_pc = label_root(_chord_at(segments, group[0].start))
        if root_pc is None or not {p % 12 for p in pitches} <= {root_pc, (root_pc + 7) % 12}:
            continue
        roots = [p for p in range(max(low_string, low - 12), low + 1) if p % 12 == root_pc]
        if not roots:
            continue
        root = roots[0]
        start = min(n.start for n in group)
        end = max(n.end for n in group)
        vel = max(n.velocity for n in group)
        for p in (root, root + 7, root + 12):
            if p not in pitches:
                inst.notes.append(pretty_midi.Note(vel, p, start, end))
                added += 1
    inst.notes.sort(key=lambda n: (n.start, n.pitch))
    return added
