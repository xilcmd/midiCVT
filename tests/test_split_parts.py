"""Tests for split_parts: move a solo out of a shared stem into its own track.

Demucs gives one guitar stem, so a rhythm part and a solo played over it
land in one MIDI track. split_parts moves the high notes in chosen bars to
a "lead guitar" track and leaves the rest as "rhythm guitar", then rebuilds
the sheet MIDI and the .gp5 from the result. Bars are counted the way the
sheet MIDI and the .gp5 show them, so the user can read bar numbers off
guitarz or MuseScore.
"""

from __future__ import annotations

from pathlib import Path

import guitarpro as gp
import numpy as np
import pretty_midi
import pytest

import midicvt
import split_parts as sp

#: Steady 120 BPM beats from t = 0: one beat every 0.5 s.
BEATS = np.arange(64) * 0.5
#: One 4/4 bar at 120 BPM, in seconds.
BAR = 2.0


# ------------------------------------------------------------- bar numbers

def test_sheet_bar_counts_like_the_sheet() -> None:
    """midicvt starts the sheet with one empty bar, so the first real beat
    is in bar 2, and each 4 beats later is the next bar."""
    assert midicvt.sheet_bar(0.0, BEATS) == 2
    assert midicvt.sheet_bar(1.9, BEATS) == 2
    assert midicvt.sheet_bar(2.0, BEATS) == 3


def test_sheet_bar_agrees_with_to_grid() -> None:
    """A note's bar from sheet_bar is the bar to_grid puts it in, even
    for a note that snaps forward across a bar line."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    inst = pretty_midi.Instrument(program=29, name="guitar")
    starts = [0.0, 1.97, 2.03, 5.5]
    # Different pitches, so to_grid's merge of same-pitch notes on one
    # grid step does not hide any of them.
    inst.notes = [pretty_midi.Note(90, 60 + i, t, t + 0.2) for i, t in enumerate(starts)]
    pm.instruments.append(inst)
    sheet = midicvt.to_grid(pm, BEATS, 120)
    sheet_bars = [int(n.start // BAR) + 1 for n in sheet.instruments[0].notes]
    assert sheet_bars == [midicvt.sheet_bar(t, BEATS) for t in starts]


# ---------------------------------------------------------------- parsing

@pytest.mark.parametrize(("text", "want"), [("33-50", (33, 50)), ("7", (7, 7)),
                                            (" 2 - 4 ", (2, 4))])
def test_parse_bars(text: str, want: tuple[int, int]) -> None:
    """Bar ranges are first-last, both included; one number is one bar."""
    assert sp.parse_bars(text) == want


@pytest.mark.parametrize("text", ["50-33", "0-4", "x", "3-"])
def test_parse_bars_rejects_bad_ranges(text: str) -> None:
    """Backwards, zero or broken ranges are errors, not silent no-ops."""
    with pytest.raises(ValueError):
        sp.parse_bars(text)


@pytest.mark.parametrize(("text", "want"), [("D4", 62), ("C#5", 73),
                                            ("Bb3", 58), ("62", 62)])
def test_parse_pitch(text: str, want: int) -> None:
    """Pitches are note names (D4 = MIDI 62) or plain MIDI numbers."""
    assert sp.parse_pitch(text) == want


# ---------------------------------------------------------------- splitting

def _guitar() -> pretty_midi.Instrument:
    """Make a real-time guitar track: a low and a high note in bars 2-5.

    Returns:
        The track; bar n (sheet numbering) starts at (n - 2) * 2 s.
    """
    inst = pretty_midi.Instrument(program=29, name="guitar")
    for bar in range(2, 6):
        t = (bar - 2) * BAR
        inst.notes += [pretty_midi.Note(90, 49, t, t + 0.4),   # C#3
                       pretty_midi.Note(90, 70, t, t + 0.4)]   # A#4
    return inst


def test_split_moves_high_notes_in_the_bars_only() -> None:
    """In bars 3-4 the A#4 goes to the lead; the C#3 stays. Outside those
    bars both notes stay in the rhythm track."""
    rhythm, lead = sp.split_instrument(_guitar(), BEATS, [(3, 4)], min_pitch=62)
    assert rhythm.name == "rhythm guitar" and lead.name == "lead guitar"
    assert rhythm.program == lead.program == 29
    lead_bars = sorted(midicvt.sheet_bar(n.start, BEATS) for n in lead.notes)
    assert lead_bars == [3, 4]
    assert all(n.pitch == 70 for n in lead.notes)
    assert len(rhythm.notes) == 6


def test_split_with_several_ranges() -> None:
    """Two bar ranges both feed the same lead track."""
    _, lead = sp.split_instrument(_guitar(), BEATS, [(2, 2), (5, 5)], min_pitch=62)
    assert sorted(midicvt.sheet_bar(n.start, BEATS) for n in lead.notes) == [2, 5]


# ------------------------------------------------------- whole output folder

@pytest.fixture
def out_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make a midicvt output folder for "Song" with guitar and bass.

    track_beats is faked with the steady test beats, so no audio is read.

    Args:
        tmp_path: pytest's per-test temp folder.
        monkeypatch: pytest's patch helper.

    Returns:
        The output folder.
    """
    monkeypatch.setattr(midicvt, "track_beats", lambda *a, **k: (120.0, BEATS))
    d = tmp_path / "Song"
    (d / "midi").mkdir(parents=True)
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    bass = pretty_midi.Instrument(program=33, name="bass")
    bass.notes = [pretty_midi.Note(90, 37, t, t + 1.0) for t in np.arange(4) * BAR]
    pm.instruments = [bass, _guitar()]
    pm.write(str(d / "Song.mid"))
    one = pretty_midi.PrettyMIDI(initial_tempo=120)
    one.instruments.append(_guitar())
    one.write(str(d / "midi" / "guitar.mid"))
    return d


def _run(d: Path, *extra: str) -> None:
    """Run the split_parts command on an output folder.

    Args:
        d: the output folder.
        *extra: more command-line arguments.
    """
    assert sp.main([str(d), "--song", "fake.mp3", *extra]) == 0


def test_main_updates_every_output(out_dir: Path) -> None:
    """One run rewrites guitar.mid, the song MIDI, the sheet MIDI and the
    .gp5, each with Rhythm Guitar and Lead Guitar instead of Guitar."""
    _run(out_dir, "--bars", "3-4", "--min-pitch", "D4")
    names = lambda pm: [i.name for i in pm.instruments]
    assert names(pretty_midi.PrettyMIDI(str(out_dir / "midi" / "guitar.mid"))) == [
        "rhythm guitar", "lead guitar"]
    assert names(pretty_midi.PrettyMIDI(str(out_dir / "Song.mid"))) == [
        "bass", "rhythm guitar", "lead guitar"]
    sheet = pretty_midi.PrettyMIDI(str(out_dir / "Song_sheet.mid"))
    lead = next(i for i in sheet.instruments if i.name == "lead guitar")
    assert sorted(int(n.start // BAR) + 1 for n in lead.notes) == [3, 4]
    tracks = [t.name for t in gp.parse(str(out_dir / "Song.gp5")).tracks]
    assert tracks == ["Bass", "Rhythm Guitar", "Lead Guitar"]


def test_main_keeps_backups_and_always_starts_from_them(out_dir: Path) -> None:
    """The first run saves the original files as .orig; a second run with
    other bars starts again from those, so earlier splits do not pile up."""
    _run(out_dir, "--bars", "3-4")
    assert (out_dir / "Song.orig.mid").is_file()
    assert (out_dir / "midi" / "guitar.orig.mid").is_file()
    _run(out_dir, "--bars", "5")
    lead = pretty_midi.PrettyMIDI(str(out_dir / "midi" / "guitar.mid")).instruments[1]
    assert sorted(midicvt.sheet_bar(n.start, BEATS) for n in lead.notes) == [5]
    orig = pretty_midi.PrettyMIDI(str(out_dir / "Song.orig.mid"))
    assert [i.name for i in orig.instruments] == ["bass", "guitar"]


def test_main_copies_tab_to_gps(out_dir: Path, tmp_path: Path) -> None:
    """--gps ROOT copies the new .gp5 into its tuning folder, like midicvt."""
    gps = tmp_path / "gps"
    _run(out_dir, "--bars", "3-4", "--gps", str(gps))
    assert (gps / "Standard" / "Song.gp5").is_file()


# ------------------------------------------------------ finding lead sections

def _song_guitar(high_bars: range, bars: range = range(2, 22)) -> pretty_midi.Instrument:
    """Make a real-time guitar: low rhythm everywhere, a high line in some bars.

    Args:
        high_bars: sheet bars that also get 6 high notes (A#4).
        bars: sheet bars that get 4 low rhythm notes (A2).

    Returns:
        The track; bar n (sheet numbering) starts at (n - 2) * 2 s.
    """
    inst = pretty_midi.Instrument(program=29, name="guitar")
    for bar in bars:
        t = (bar - 2) * BAR
        inst.notes += [pretty_midi.Note(90, 45, t + k * 0.5, t + k * 0.5 + 0.4)
                       for k in range(4)]
        if bar in high_bars:
            inst.notes += [pretty_midi.Note(90, 70, t + k * 0.3, t + k * 0.3 + 0.2)
                           for k in range(6)]
    return inst


def test_find_lead_sections_finds_a_solo() -> None:
    """Bars 8-13 carry a high line over the rhythm: the section found
    covers them, give or take the 1-bar padding and edge blur."""
    beats = np.arange(100) * 0.5
    sections = sp.find_lead_sections(_song_guitar(range(8, 14)), beats)
    assert len(sections) == 1
    first, last = sections[0]
    assert 6 <= first <= 8 and 13 <= last <= 15


def test_find_lead_sections_none_in_a_plain_rhythm_part() -> None:
    """Low rhythm notes only: no lead section, nothing to split."""
    beats = np.arange(100) * 0.5
    assert sp.find_lead_sections(_song_guitar(range(0)), beats) == []


def test_find_lead_sections_ignores_a_one_bar_fill() -> None:
    """One high bar is a fill, not a solo: too short to count. (Two high
    bars do count since 2026-12-01: the reference tabs show 2-bar lead
    phrases are real lead.)"""
    beats = np.arange(100) * 0.5
    assert sp.find_lead_sections(_song_guitar(range(10, 11)), beats) == []


def test_find_lead_sections_finds_a_3_bar_solo() -> None:
    """A short solo (bars 10-12) is found. Reference tabs (Fly by Night,
    La Grange, Limelight) have short solo phrases that the old 6-bar
    averaging diluted below the threshold. The end may run up to 2 bars
    late (1 bar of averaging blur plus 1 bar of padding); that is safe,
    since only high notes move."""
    beats = np.arange(100) * 0.5
    sections = sp.find_lead_sections(_song_guitar(range(10, 13)), beats)
    assert len(sections) == 1
    first, last = sections[0]
    assert 9 <= first <= 10 and 12 <= last <= 14


def test_find_lead_sections_finds_several() -> None:
    """A song with two solos gives two sections, in order."""
    beats = np.arange(100) * 0.5
    inst = _song_guitar(range(5, 10))
    inst.notes += _song_guitar(range(30, 36), bars=range(22, 42)).notes
    sections = sp.find_lead_sections(inst, beats)
    assert len(sections) == 2
    assert sections[0][1] < sections[1][0]


def test_default_min_pitch_is_c_sharp_4() -> None:
    """The house rule: lead notes are C#4 (MIDI 61) and up."""
    assert sp.DEFAULT_MIN_PITCH == 61


def test_main_without_bars_auto_detects(out_dir: Path) -> None:
    """With no --bars the lead sections are found automatically; the
    test guitar's high notes in bars 2-5 all go to the lead."""
    _run(out_dir)
    lead = pretty_midi.PrettyMIDI(str(out_dir / "midi" / "guitar.mid")).instruments[1]
    assert sorted(midicvt.sheet_bar(n.start, BEATS) for n in lead.notes) == [2, 3, 4, 5]


def test_main_resplits_a_song_that_was_auto_split(out_dir: Path) -> None:
    """A full midicvt run already splits the guitar into rhythm + lead.
    split_parts must still work on it: it joins the two back into one
    guitar first, then splits again with the bars given."""
    for p in (out_dir / "Song.mid", out_dir / "midi" / "guitar.mid"):
        pm = pretty_midi.PrettyMIDI(str(p))
        names = [i.name for i in pm.instruments]
        gtr = pm.instruments[names.index("guitar")]
        rhythm, lead = sp.split_instrument(gtr, BEATS, [(2, 3)], min_pitch=62)
        pm.instruments[names.index("guitar"):names.index("guitar") + 1] = [rhythm, lead]
        pm.write(str(p))
    _run(out_dir, "--bars", "5")
    pm = pretty_midi.PrettyMIDI(str(out_dir / "midi" / "guitar.mid"))
    assert [i.name for i in pm.instruments] == ["rhythm guitar", "lead guitar"]
    assert sorted(midicvt.sheet_bar(n.start, BEATS) for n in pm.instruments[1].notes) == [5]
    assert len(pm.instruments[0].notes) + len(pm.instruments[1].notes) == 8


def test_main_lead_zone_flag_reaches_the_tab(out_dir: Path, monkeypatch) -> None:
    """split_parts passes --lead-zone to the tab writer too."""
    seen = []
    real = sp.write_gp5

    def spy(*args, **kwargs):
        seen.append(kwargs.get("lead_zone", "unset"))
        return real(*args, **kwargs)

    monkeypatch.setattr(sp, "write_gp5", spy)
    _run(out_dir)
    _run(out_dir, "--lead-zone", "off")
    assert seen == [sp.LEAD_ZONE_FRETS, None]
