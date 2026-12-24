"""Tests for timing: real bar lines and real note starts.

Two timing faults showed on Weatherman. The sheet put bar lines at the
first beat librosa found, which need not be beat 1 of a bar; madmom's
downbeat model knows where bars start. And Basic Pitch starts distorted
chords 0.1-0.2 s after their real attack; the attack is plain to see in
the stem's loudness, so note starts are moved back to it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

import midicvt

SR = 22050


# ------------------------------------------------------------- downbeats

def test_beats_start_at_the_first_downbeat() -> None:
    """madmom gives (time, beat number) rows. The beat grid must start
    at the first beat numbered 1, so the sheet's bar 2 starts on a real
    downbeat; earlier beats (a pickup) fall into the empty first bar."""
    rows = np.array([[0.2, 3], [0.6, 4], [1.0, 1], [1.4, 2], [1.8, 3],
                     [2.2, 4], [2.6, 1], [3.0, 2]])
    tempo, beats = midicvt.beats_from_downbeats(rows)
    assert beats[0] == 1.0
    assert list(beats) == [1.0, 1.4, 1.8, 2.2, 2.6, 3.0]
    assert round(tempo) == 150


def test_pickup_notes_land_in_the_first_bar() -> None:
    """A note on the pickup beat (0.6 s, one beat before the downbeat)
    lands on beat 4 of the empty first bar, and the downbeat on bar 2."""
    rows = np.array([[0.2, 3], [0.6, 4], [1.0, 1], [1.4, 2], [1.8, 3],
                     [2.2, 4], [2.6, 1], [3.0, 2], [3.4, 3], [3.8, 4]])
    _, beats = midicvt.beats_from_downbeats(rows)
    assert midicvt.sheet_beat(0.6, beats) == 3.0
    assert midicvt.sheet_bar(1.0, beats) == 2
    assert midicvt.sheet_bar(2.6, beats) == 3


def test_beats_without_any_downbeat_keep_all_beats() -> None:
    """If madmom marks no downbeat, every beat is kept as is."""
    rows = np.array([[0.5, 2], [1.0, 3], [1.5, 4]])
    _, beats = midicvt.beats_from_downbeats(rows)
    assert list(beats) == [0.5, 1.0, 1.5]


# ---------------------------------------------------------- note starts

def _bursts(path: Path, times: list[float], seconds: float = 4.0) -> Path:
    """Write a stem with loud 0.3 s tone bursts at the given times.

    Args:
        path: file to write.
        times: burst start times in seconds.
        seconds: total length.

    Returns:
        The path.
    """
    y = np.zeros(int(seconds * SR), dtype=np.float32)
    t = np.arange(int(0.3 * SR)) / SR
    # Smooth fade to zero: a hard cut would click and look like an attack.
    fade = np.exp(-t * 4) * np.linspace(1.0, 0.0, t.size) ** 2
    burst = (0.5 * np.sin(2 * np.pi * 110 * t) * fade).astype(np.float32)
    for s in times:
        i = int(s * SR)
        y[i:i + burst.size] += burst
    sf.write(path, y, SR)
    return path


def _inst(starts: list[float]) -> pretty_midi.Instrument:
    """Make a track with one note ending 0.5 s after each start.

    Args:
        starts: note start times.

    Returns:
        The track.
    """
    inst = pretty_midi.Instrument(program=29, name="guitar")
    inst.notes = [pretty_midi.Note(80, 50, s, s + 0.5) for s in starts]
    return inst


def test_late_note_moves_back_to_the_attack(tmp_path: Path) -> None:
    """A note marked 0.15 s after a real attack starts at the attack;
    its end stays where it was."""
    wav = _bursts(tmp_path / "s.wav", [1.0, 2.5])
    inst = _inst([1.15, 2.62])
    assert midicvt.snap_onsets(inst, wav) == 2
    starts = [round(n.start, 2) for n in inst.notes]
    assert all(abs(a - b) <= 0.03 for a, b in zip(starts, [1.0, 2.5]))
    assert [round(n.end, 2) for n in inst.notes] == [1.65, 3.12]


def test_note_without_a_nearby_attack_stays(tmp_path: Path) -> None:
    """No attack in the 0.25 s before a note: it is not moved."""
    wav = _bursts(tmp_path / "s.wav", [1.0])
    inst = _inst([2.0])
    assert midicvt.snap_onsets(inst, wav) == 0
    assert inst.notes[0].start == 2.0


def _notes(*spans: tuple[float, float]) -> pretty_midi.Instrument:
    """Make a track of D3 notes from (start, end) pairs.

    Args:
        *spans: start and end of each note in seconds.

    Returns:
        The track.
    """
    inst = pretty_midi.Instrument(program=29, name="guitar")
    inst.notes = [pretty_midi.Note(80, 50, s, e) for s, e in spans]
    return inst


def test_restrike_without_attack_joins_the_held_note(tmp_path: Path) -> None:
    """Weatherman's case: one chord rings 1.0-1.6 s, and Basic Pitch also
    starts the same note again at 1.36 s with no strum in the audio. The
    copy is joined to the held note: one note, 1.0-1.6 s."""
    wav = _bursts(tmp_path / "s.wav", [1.0])
    inst = _notes((1.0, 1.6), (1.36, 1.6))
    assert midicvt.merge_restrikes(inst, wav) == 1
    assert [(n.start, n.end) for n in inst.notes] == [(1.0, 1.6)]


def test_restrike_extends_the_held_note(tmp_path: Path) -> None:
    """A copy that rings past the held note makes the held note longer."""
    wav = _bursts(tmp_path / "s.wav", [1.0])
    inst = _notes((1.0, 1.5), (1.3, 1.9))
    midicvt.merge_restrikes(inst, wav)
    assert [(n.start, n.end) for n in inst.notes] == [(1.0, 1.9)]


def test_real_restrike_is_kept(tmp_path: Path) -> None:
    """A second strum with its own attack in the audio is a real note,
    even while the first one still rings."""
    wav = _bursts(tmp_path / "s.wav", [1.0, 1.5])
    inst = _notes((1.0, 1.8), (1.5, 2.0))
    assert midicvt.merge_restrikes(inst, wav) == 0
    assert len(inst.notes) == 2


def test_other_pitch_is_never_joined(tmp_path: Path) -> None:
    """Only the same pitch is joined: a new note on another pitch
    starts without an attack when it is picked softly."""
    wav = _bursts(tmp_path / "s.wav", [1.0])
    inst = _notes((1.0, 1.6))
    inst.notes.append(pretty_midi.Note(80, 57, 1.3, 1.6))
    assert midicvt.merge_restrikes(inst, wav) == 0
    assert len(inst.notes) == 2


def test_note_after_a_gap_is_kept(tmp_path: Path) -> None:
    """A same-pitch note that starts after the first one stopped is a
    new note, attack or not."""
    wav = _bursts(tmp_path / "s.wav", [1.0])
    inst = _notes((1.0, 1.3), (1.6, 2.0))
    assert midicvt.merge_restrikes(inst, wav) == 0


def test_note_is_never_moved_onto_an_earlier_note_attack(tmp_path: Path) -> None:
    """A note 0.4 s after an attack belongs to its own (unseen) attack,
    not the earlier one: it stays put."""
    wav = _bursts(tmp_path / "s.wav", [1.0])
    inst = _inst([1.4])
    midicvt.snap_onsets(inst, wav)
    assert inst.notes[0].start == 1.4


def test_sheet_keeps_chord_names_on_the_grid() -> None:
    """Chord names (MIDI text events) move to the sheet grid with the
    notes, so a chord heard 0.02 s early still sits on its beat."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    pm.instruments = [_inst([1.0])]
    pm.text_events = [pretty_midi.Text("D", 0.98)]
    beats = np.arange(0.0, 8.0, 0.5)
    sheet = midicvt.to_grid(pm, beats, 120)
    note = sheet.instruments[0].notes[0]
    assert [(t.text, t.time) for t in sheet.text_events] == [("D", note.start)]


def test_shift_starts_moves_notes_earlier_and_keeps_ends() -> None:
    """Basic Pitch guitar notes sit ~30 ms late on the beat grid (median
    over 7 reference tabs); shift_starts moves every start earlier by the
    given time, never below 0 s, and leaves note ends alone."""
    inst = _inst([0.01, 1.0])
    midicvt.shift_starts(inst, 0.03)
    assert [round(n.start, 3) for n in inst.notes] == [0.0, 0.97]
    assert [round(n.end, 3) for n in inst.notes] == [0.51, 1.5]


def test_sheet_keeps_lyrics_on_the_grid() -> None:
    """MIDI lyric events move to the sheet grid like the notes."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    pm.instruments = [_inst([1.0])]
    pm.lyrics = [pretty_midi.Lyric("man", 0.98)]
    sheet = midicvt.to_grid(pm, np.arange(0.0, 8.0, 0.5), 120)
    note = sheet.instruments[0].notes[0]
    assert [(t.text, t.time) for t in sheet.lyrics] == [("man", note.start)]
