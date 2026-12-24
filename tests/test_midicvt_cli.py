"""Tests for the midicvt command's outputs.

The ML steps (Demucs, Basic Pitch, ADTOF) are slow and need models, so
they are replaced with fakes here. What is tested is the wiring: given
stems and notes, the command writes the real-time MIDI, the sheet MIDI and
the Guitar Pro 5 file, and passes the tuning choice on.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import guitarpro as gp
import numpy as np
import pretty_midi
import pytest
import soundfile as sf

import midicvt


@pytest.fixture
def fake_song(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make a short song file and replace every ML step with a fake.

    Args:
        tmp_path: pytest's per-test temp folder.
        monkeypatch: pytest's patch helper.

    Returns:
        Path of the fake song file.
    """
    sr = 22050
    song = tmp_path / "Fake Song.wav"
    # A steady tone, not silence: the bleed gate must see a live stem.
    t = np.arange(sr * 8) / sr
    sf.write(song, (0.3 * np.sin(2 * np.pi * 110 * t)).astype(np.float32), sr)

    stems = {name: song for name in ("guitar", "bass", "drums")}
    beats = np.arange(16) * 0.5  # steady 120 BPM
    monkeypatch.setattr(midicvt, "split_song", lambda *a, **k: stems)
    monkeypatch.setattr(midicvt, "is_silent", lambda *a, **k: False)
    monkeypatch.setattr(midicvt, "track_beats", lambda *a, **k: (120.0, beats))

    def pitched(stem: str, wav: Path) -> pretty_midi.Instrument:
        """Fake Basic Pitch: one note per beat on the beat times."""
        inst = pretty_midi.Instrument(program=29 if stem == "guitar" else 33, name=stem)
        pitch = 38 if stem == "guitar" else 40
        inst.notes = [pretty_midi.Note(90, pitch, t, t + 0.4) for t in beats]
        return inst

    def drums(wav: Path, work: Path) -> pretty_midi.Instrument:
        """Fake ADTOF: a kick on every beat."""
        inst = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
        inst.notes = [pretty_midi.Note(100, 36, t, t + 0.08) for t in beats]
        return inst

    monkeypatch.setattr(midicvt, "transcribe_pitched", pitched)
    # The guitar's default note finder (dettato) gets the same fake notes.
    monkeypatch.setattr(midicvt, "transcribe_dettato", pitched)
    monkeypatch.setattr(midicvt, "transcribe_drums_adtof", drums)
    # No chord model in tests: "no chord" everywhere unless a test says so.
    monkeypatch.setattr(midicvt, "chord_segments", lambda *a, **k: [])
    # No ffmpeg in tests (CI has none): the companion's MP3s are byte copies.
    monkeypatch.setattr(midicvt, "encode_mp3", lambda src, dest: shutil.copyfile(src, dest))
    # No Whisper in tests: no words heard unless a test says so.
    import lyrics
    monkeypatch.setattr(lyrics, "transcribe_words", lambda *a, **k: None)
    return song


def test_cli_writes_midi_sheet_and_gp5(fake_song: Path, tmp_path: Path) -> None:
    """One run writes all three files, and the .gp5 holds the stems as
    Guitar, Bass and Drums tracks at the song's tempo."""
    out = tmp_path / "out"
    assert midicvt.main([str(fake_song), "-o", str(out)]) == 0
    assert (out / "Fake Song.mid").is_file()
    assert (out / "Fake Song_sheet.mid").is_file()
    song = gp.parse(str(out / "Fake Song.gp5"))
    assert song.title == "Fake Song"
    assert song.tempo == 120
    assert [t.name for t in song.tracks] == ["Bass", "Drums", "Guitar"]


def test_cli_auto_tuning_picks_drop_d(fake_song: Path, tmp_path: Path) -> None:
    """The fake guitar plays low D all the time, so auto tuning writes a
    Drop D guitar."""
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out)])
    guitar = gp.parse(str(out / "Fake Song.gp5")).tracks[2]
    assert guitar.strings[-1].value == 38


def test_cli_tuning_flag_forces_standard(fake_song: Path, tmp_path: Path) -> None:
    """--tuning standard overrides the guess: the guitar stays in E, and
    the low D notes are moved up an octave instead."""
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out), "--tuning", "standard"])
    guitar = gp.parse(str(out / "Fake Song.gp5")).tracks[2]
    assert guitar.strings[-1].value == 40


def test_cli_gp5_dir_copies_the_tab(fake_song: Path, tmp_path: Path) -> None:
    """--gp5-dir also puts the .gp5 in another folder, such as the guitarz
    collection (~/gps/...), so the song shows up in guitarz at once."""
    out = tmp_path / "out"
    gps = tmp_path / "gps" / "DropD"
    midicvt.main([str(fake_song), "-o", str(out), "--gp5-dir", str(gps)])
    assert (gps / "Fake Song.gp5").is_file()


def test_cli_gps_puts_the_tab_in_its_tuning_folder(fake_song: Path, tmp_path: Path) -> None:
    """--gps ROOT copies the tab into ROOT/<tuning folder>: the fake guitar
    plays low D, so it lands in ROOT/DropD."""
    out = tmp_path / "out"
    gps = tmp_path / "gps"
    midicvt.main([str(fake_song), "-o", str(out), "--gps", str(gps)])
    assert (gps / "DropD" / "Fake Song.gp5").is_file()


def test_cli_gps_follows_a_forced_tuning(fake_song: Path, tmp_path: Path) -> None:
    """With --tuning dsharp, the tab goes to ROOT/D# and is written in D#."""
    out = tmp_path / "out"
    gps = tmp_path / "gps"
    midicvt.main([str(fake_song), "-o", str(out), "--gps", str(gps),
                  "--tuning", "dsharp"])
    tab = gps / "D#" / "Fake Song.gp5"
    assert tab.is_file()
    assert gp.parse(str(tab)).tracks[2].strings[-1].value == 39


def _high_guitar(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the fake guitar play a rhythm note plus a high lead note on
    every beat, so the whole fake song reads as a guitar solo.

    Args:
        monkeypatch: pytest's patch helper.
    """
    fake = midicvt.transcribe_pitched

    def pitched(stem: str, wav: Path) -> pretty_midi.Instrument:
        """Fake Basic Pitch: the usual notes, plus A#4 on the guitar."""
        inst = fake(stem, wav)
        if stem == "guitar":
            inst.notes += [pretty_midi.Note(90, 70, n.start, n.end) for n in inst.notes]
        return inst

    monkeypatch.setattr(midicvt, "transcribe_pitched", pitched)
    monkeypatch.setattr(midicvt, "transcribe_dettato", pitched)


def test_cli_splits_lead_guitar_by_default(fake_song: Path, tmp_path: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """The house convention: a run finds lead sections and splits the
    guitar into Rhythm Guitar and Lead Guitar on its own."""
    _high_guitar(monkeypatch)
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out)])
    names = [t.name for t in gp.parse(str(out / "Fake Song.gp5")).tracks]
    assert names == ["Bass", "Drums", "Rhythm Guitar", "Lead Guitar"]
    stem = pretty_midi.PrettyMIDI(str(out / "midi" / "guitar.mid"))
    assert [i.name for i in stem.instruments] == ["rhythm guitar", "lead guitar"]


def test_cli_no_lead_split_keeps_one_guitar(fake_song: Path, tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """--no-lead-split turns the convention off: one Guitar track."""
    _high_guitar(monkeypatch)
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out), "--no-lead-split"])
    names = [t.name for t in gp.parse(str(out / "Fake Song.gp5")).tracks]
    assert names == ["Bass", "Drums", "Guitar"]


def _half_silent_bass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the fake bass a stem that is silent for its first 4 seconds.

    Args:
        tmp_path: pytest's per-test temp folder.
        monkeypatch: pytest's patch helper.
    """
    sr = 22050
    t = np.arange(sr * 4) / sr
    tone = (0.3 * np.sin(2 * np.pi * 55 * t)).astype(np.float32)
    bass_wav = tmp_path / "bass.wav"
    sf.write(bass_wav, np.concatenate([np.zeros(sr * 4, dtype=np.float32), tone]), sr)
    stems = dict(midicvt.split_song())
    stems["bass"] = bass_wav
    monkeypatch.setattr(midicvt, "split_song", lambda *a, **k: stems)


def test_cli_gates_bleed_by_default(fake_song: Path, tmp_path: Path,
                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake bass notes fall every half second, but the bass stem is silent
    for the first 4 s: only the notes on the live half survive."""
    _half_silent_bass(tmp_path, monkeypatch)
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out)])
    bass = pretty_midi.PrettyMIDI(str(out / "midi" / "bass.mid")).instruments[0]
    assert bass.notes and min(n.start for n in bass.notes) >= 3.9


def test_cli_no_gate_keeps_bleed(fake_song: Path, tmp_path: Path,
                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """--no-gate turns the gate off: every fake bass note stays."""
    _half_silent_bass(tmp_path, monkeypatch)
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out), "--no-gate"])
    bass = pretty_midi.PrettyMIDI(str(out / "midi" / "bass.mid")).instruments[0]
    assert len(bass.notes) == 16


def test_cli_run_removes_stale_split_backups(fake_song: Path, tmp_path: Path) -> None:
    """split_parts always starts from its *.orig.* backups. A new midicvt
    run makes fresh outputs, so older backups would bring back old notes
    (for example bleed notes from before the gate): the run deletes them."""
    out = tmp_path / "out"
    (out / "midi").mkdir(parents=True)
    stale = [out / "Fake Song.orig.mid", out / "Fake Song_sheet.orig.mid",
             out / "Fake Song.orig.gp5", out / "midi" / "guitar.orig.mid"]
    for p in stale:
        p.write_bytes(b"old")
    midicvt.main([str(fake_song), "-o", str(out)])
    assert not any(p.exists() for p in stale)


def test_cli_fills_power_chords_by_default(fake_song: Path, tmp_path: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """With the chord model saying D, the fake guitar's lone low D notes
    become D power chords (D2-A2-D3) in the guitar MIDI."""
    monkeypatch.setattr(midicvt, "chord_segments", lambda *a, **k: [(0.0, 99.0, "D:maj")])
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out)])
    gtr = pretty_midi.PrettyMIDI(str(out / "midi" / "guitar.mid")).instruments[0]
    first = sorted(n.pitch for n in gtr.notes if n.start == min(m.start for m in gtr.notes))
    assert first == [38, 45, 50]


def test_cli_tuning_comes_from_heard_notes_not_filled_ones(
        fake_song: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The tuning is decided once, from what Basic Pitch heard. Notes the
    chord fill adds must not count: on Hells Bells a first Drop D guess
    made the fill write low D power chords, which then "proved" Drop D.
    Here the guitar plays only A2, and a fake fill adds low D notes; the
    tab must stay in standard tuning."""
    def pitched(stem: str, wav: Path) -> pretty_midi.Instrument:
        """Fake Basic Pitch: A2 on every beat (bass: E2)."""
        inst = pretty_midi.Instrument(program=29 if stem == "guitar" else 33, name=stem)
        inst.notes = [pretty_midi.Note(90, 45 if stem == "guitar" else 40, t, t + 0.4)
                      for t in np.arange(16) * 0.5]
        return inst

    def fill(inst: pretty_midi.Instrument, segments: list, low: int) -> int:
        """Fake chord fill: add a low D under every note."""
        added = [pretty_midi.Note(n.velocity, 38, n.start, n.end) for n in inst.notes]
        inst.notes += added
        return len(added)

    import chordfill
    monkeypatch.setattr(midicvt, "transcribe_pitched", pitched)
    monkeypatch.setattr(midicvt, "transcribe_dettato", pitched)
    monkeypatch.setattr(chordfill, "fill_power_chords", fill)
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out), "--no-lead-split"])
    guitar = next(t for t in gp.parse(str(out / "Fake Song.gp5")).tracks if t.name == "Guitar")
    assert guitar.strings[-1].value == 40


def test_cli_no_chord_fill_keeps_heard_notes(fake_song: Path, tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """--no-chord-fill keeps only what Basic Pitch heard."""
    monkeypatch.setattr(midicvt, "chord_segments", lambda *a, **k: [(0.0, 99.0, "D:maj")])
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out), "--no-chord-fill"])
    gtr = pretty_midi.PrettyMIDI(str(out / "midi" / "guitar.mid")).instruments[0]
    assert {n.pitch for n in gtr.notes} == {38}


def test_cli_guitar_starts_are_moved_earlier(fake_song: Path, tmp_path: Path) -> None:
    """With Basic Pitch on the guitar, its note starts are moved
    GUITAR_EARLY_SEC earlier (Basic Pitch is late on guitar); the bass is
    not changed."""
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out), "--no-chord-fill", "--no-lead-split",
                  "--guitar-notes", "basic-pitch"])
    gtr = pretty_midi.PrettyMIDI(str(out / "midi" / "guitar.mid")).instruments[0]
    bass = pretty_midi.PrettyMIDI(str(out / "midi" / "bass.mid")).instruments[0]
    beat = 2.0  # a fake note starts on every beat (0.5 s apart)
    g = min(gtr.notes, key=lambda n: abs(n.start - beat))
    b = min(bass.notes, key=lambda n: abs(n.start - beat))
    assert abs(g.start - (beat - midicvt.GUITAR_EARLY_SEC)) < 1e-3
    assert abs(b.start - beat) < 1e-3


def test_cli_lead_zone_flag_reaches_the_tab(fake_song: Path, tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """--lead-zone goes to the tab writer: the default zone, a range, or
    "off" (None)."""
    import gp5export
    seen = []
    real = gp5export.write_gp5

    def spy(*args, **kwargs):
        seen.append(kwargs.get("lead_zone", args[4] if len(args) > 4 else "unset"))
        return real(*args, **kwargs)

    monkeypatch.setattr(gp5export, "write_gp5", spy)
    for extra in ([], ["--lead-zone", "5-12"], ["--lead-zone", "off"]):
        midicvt.main([str(fake_song), "-o", str(tmp_path / "out"), "--no-companion", *extra])
    assert seen == [gp5export.LEAD_ZONE_FRETS, (5, 12), None]


def test_cli_guitar_notes_dettato_skips_basic_pitch_fixes(
        fake_song: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--guitar-notes dettato writes dettato's guitar notes as they are: the
    onset snap, restrike merge and early shift were measured to make them
    worse (tools/FIDELITY.md). The bass still comes from Basic Pitch."""
    beats = np.arange(16) * 0.5
    seen = []

    def det(stem: str, wav: Path) -> pretty_midi.Instrument:
        seen.append(stem)
        inst = pretty_midi.Instrument(program=29, name=stem)
        # Two touching same-pitch notes: the restrike merge would join them.
        inst.notes = [pretty_midi.Note(90, 52, t, t + 0.5) for t in beats]
        return inst

    monkeypatch.setattr(midicvt, "transcribe_dettato", det)
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out), "--no-chord-fill", "--no-lead-split",
                  "--guitar-notes", "dettato"])
    assert seen == ["guitar"]
    gtr = pretty_midi.PrettyMIDI(str(out / "midi" / "guitar.mid")).instruments[0]
    assert sorted(round(n.start, 3) for n in gtr.notes) == [round(t, 3) for t in beats]
    bass = pretty_midi.PrettyMIDI(str(out / "midi" / "bass.mid")).instruments[0]
    assert {n.pitch for n in bass.notes} == {40}


def test_cli_guitar_notes_basic_pitch_still_works(
        fake_song: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--guitar-notes basic-pitch brings back the old note finder for the guitar."""
    def boom(*a, **k):
        raise AssertionError("dettato must not run with --guitar-notes basic-pitch")

    monkeypatch.setattr(midicvt, "transcribe_dettato", boom)
    midicvt.main([str(fake_song), "-o", str(tmp_path / "out"), "--no-lead-split",
                  "--guitar-notes", "basic-pitch"])


def test_cli_dettato_tuning_comes_from_basic_pitch(
        fake_song: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With dettato writing the guitar notes, the tuning is still decided
    from Basic Pitch's guitar notes: the 3% low-note rule was measured on
    them, and dettato's low notes moved 6 of 24 songs to another tuning
    (Till We Say Goodbye to D#). Here Basic Pitch hears low D (the fixture)
    and dettato hears only A2: the tab is Drop D."""
    def det(stem: str, wav: Path) -> pretty_midi.Instrument:
        inst = pretty_midi.Instrument(program=29, name=stem)
        inst.notes = [pretty_midi.Note(90, 45, t, t + 0.4) for t in np.arange(16) * 0.5]
        return inst

    monkeypatch.setattr(midicvt, "transcribe_dettato", det)
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out), "--no-lead-split", "--no-chord-fill"])
    guitar = next(t for t in gp.parse(str(out / "Fake Song.gp5")).tracks if t.name == "Guitar")
    assert guitar.strings[-1].value == 38
    tab = pretty_midi.PrettyMIDI(str(out / "midi" / "guitar.mid")).instruments[0]
    assert {n.pitch for n in tab.notes} == {45}


def _with_vocals(monkeypatch: pytest.MonkeyPatch, song: Path, words: list[dict]) -> None:
    """Add a vocal stem to the fake song, and fake Whisper's words.

    Args:
        monkeypatch: pytest's patch helper.
        song: the fake song (it doubles as every stem).
        words: what the fake Whisper hears.
    """
    import lyrics
    stems = {name: song for name in ("guitar", "bass", "drums", "vocals")}
    monkeypatch.setattr(midicvt, "split_song", lambda *a, **k: stems)
    monkeypatch.setattr(lyrics, "transcribe_words", lambda *a, **k: words)


WORDS = [{"start": 2.0, "end": 2.9, "word": "Weatherman,", "p": 0.99},
         {"start": 3.0, "end": 3.3, "word": "do", "p": 0.98},
         {"start": 3.5, "end": 3.8, "word": "best", "p": 0.97}]


def test_cli_writes_lyrics_on_the_vocals_track(fake_song: Path, tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """With Whisper's words, the vocal track gets one note per syllable
    (weath-er-man do best = 5) and the tab carries the text on it."""
    _with_vocals(monkeypatch, fake_song, WORDS)
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out)])
    song = gp.parse(str(out / "Fake Song.gp5"))
    vocals = next(t for t in song.tracks if t.name == "Vocals")
    sung = [b for m in vocals.measures for v in m.voices for b in v.beats
            if b.notes and all(n.type != gp.NoteType.tie for n in b.notes)]
    assert len(sung) == 5
    assert song.lyrics.trackChoice == vocals.number
    assert song.lyrics.lines[0].lyrics == "Weath-er-man do best"


def test_cli_no_lyrics_keeps_the_heard_vocal_notes(fake_song: Path, tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """--no-lyrics: no Whisper, the vocal notes stay as Basic Pitch heard
    them, and the lyrics block stays empty."""
    _with_vocals(monkeypatch, fake_song, WORDS)
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out), "--no-lyrics"])
    song = gp.parse(str(out / "Fake Song.gp5"))
    assert all(line.lyrics == "" for line in song.lyrics.lines)


def test_cli_words_file_replaces_whisper(fake_song: Path, tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """--words FILE uses a hand-corrected word list instead of Whisper:
    here "Weatherman," is removed, leaving "do best"."""
    import json
    _with_vocals(monkeypatch, fake_song, WORDS)
    words = tmp_path / "fixed.words.json"
    words.write_text(json.dumps(WORDS[1:]))
    out = tmp_path / "out"
    midicvt.main([str(fake_song), "-o", str(out), "--words", str(words)])
    assert gp.parse(str(out / "Fake Song.gp5")).lyrics.lines[0].lyrics == "do best"
