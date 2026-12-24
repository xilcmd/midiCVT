"""Tests for gp5export: grid MIDI in, Guitar Pro 5 tab out.

These pin down the four jobs of the exporter: cutting note lengths into
values Guitar Pro can write, picking a string and fret for every pitch,
choosing a tuning, and writing a .gp5 file that Guitar Pro (and guitarz,
through pyguitarpro and alphaTab) reads back with the same notes.
"""

from __future__ import annotations

from pathlib import Path

import guitarpro as gp
import pretty_midi
import pytest

import gp5export as gx

STEPS_PER_BAR = 16  # 4/4 in sixteenth notes


# ---------------------------------------------------------------- durations

@pytest.mark.parametrize("steps", range(1, STEPS_PER_BAR + 1))
def test_split_steps_sums_to_length_with_valid_values(steps: int) -> None:
    """Every length from a 1/16 note to a whole bar splits into real
    Guitar Pro durations (plain or dotted) that add up exactly."""
    parts = gx.split_steps(steps)
    assert parts, "a positive length must give at least one duration"
    total = 0
    for value, dotted in parts:
        assert value in (1, 2, 4, 8, 16)
        base = STEPS_PER_BAR // value
        total += base + base // 2 if dotted else base
    assert total == steps


def test_split_steps_uses_one_dotted_value_where_it_fits() -> None:
    """A dotted quarter (6 sixteenths) is one beat, not quarter + eighth,
    so the tab stays readable."""
    assert gx.split_steps(6) == [(4, True)]
    assert gx.split_steps(12) == [(2, True)]


# ----------------------------------------------------------------- fingering

def _sounds(tuning: list[int], frets: list[tuple[int, int]]) -> list[int]:
    """Return the pitches a list of (string, fret) positions plays.

    Args:
        tuning: open-string MIDI pitches, string 1 (highest) first.
        frets: (string, fret) pairs, strings 1-based.

    Returns:
        The sounding MIDI pitches, sorted.
    """
    return sorted(tuning[s - 1] + f for s, f in frets)


def test_fret_chord_open_low_e_on_standard() -> None:
    """Low E (MIDI 40) on a standard guitar is the open 6th string."""
    assert gx.fret_chord([40], gx.TUNINGS["standard"], hand=0) == [(6, 0)]


def test_fret_chord_plays_every_pitch_on_its_own_string() -> None:
    """An E major chord is fingered with one note per string, and the
    positions sound exactly the requested pitches."""
    chord = [40, 47, 52, 56, 59, 64]
    tuning = gx.TUNINGS["standard"]
    frets = gx.fret_chord(chord, tuning, hand=0)
    assert len({s for s, _ in frets}) == len(frets)
    assert _sounds(tuning, frets) == sorted(chord)
    assert all(0 <= f <= gx.MAX_FRET for _, f in frets)


def test_fret_chord_stays_near_the_hand() -> None:
    """With the hand up at fret 7, A3 (57) is played at fret 7 on the
    D string, not at fret 2 on the G string far from the hand."""
    tuning = gx.TUNINGS["standard"]
    assert gx.fret_chord([57], tuning, hand=7) == [(4, 7)]


def test_fret_chord_moves_low_notes_up_an_octave() -> None:
    """D2 (38) is below a standard guitar's range, so it is played an
    octave up instead of being lost."""
    tuning = gx.TUNINGS["standard"]
    frets = gx.fret_chord([38], tuning, hand=0)
    assert _sounds(tuning, frets) == [50]


def test_fret_chord_drop_d_plays_low_d_open() -> None:
    """In Drop D the same D2 is the open 6th string."""
    assert gx.fret_chord([38], gx.TUNINGS["dropd"], hand=0) == [(6, 0)]


def test_fret_chord_drops_extra_notes_when_strings_run_out() -> None:
    """A 5-note cluster on a 4-string bass keeps 4 notes (one per string)
    instead of failing."""
    frets = gx.fret_chord([28, 33, 38, 43, 48], gx.TUNINGS["bass"], hand=0)
    assert len(frets) == 4
    assert len({s for s, _ in frets}) == 4


# -------------------------------------------------------------------- tuning

def test_choose_tuning_standard_without_low_d() -> None:
    """Guitar notes that never go below E2 give standard tuning."""
    assert gx.choose_tuning([40, 45, 52, 64] * 10) == "standard"


def test_choose_tuning_drop_d_with_low_d_notes() -> None:
    """A part that keeps hitting D2 / D#2 is in Drop D."""
    assert gx.choose_tuning([38] * 20 + [45, 50] * 40) == "dropd"


def test_choose_tuning_ignores_a_stray_low_note() -> None:
    """One D2 among hundreds of notes is bleed or a wrong note, not a
    reason to retune."""
    assert gx.choose_tuning([38] + [45, 52] * 200) == "standard"


def test_choose_tuning_needs_3_percent_low_d() -> None:
    """Measured on reference tabs: standard-tuned songs still show 1-1.2%
    D2 notes (octave errors and bass leaking into the guitar stem; Fly by
    Night, Hells Bells), while a Drop D song shows ~5% (Higher). So 2%
    stays standard and 4% is Drop D."""
    assert gx.choose_tuning([38] * 20 + [45] * 980) == "standard"
    assert gx.choose_tuning([38] * 40 + [45] * 960) == "dropd"


# --------------------------------------------------------- round trip to GP5

TEMPO = 120
SPB = 60.0 / TEMPO
STEP = SPB / 4


def _note(pitch: int, start_step: int, length_steps: int) -> pretty_midi.Note:
    """Make a MIDI note placed on the sixteenth-note grid.

    Args:
        pitch: MIDI pitch.
        start_step: start, in sixteenths from the song start.
        length_steps: length in sixteenths.

    Returns:
        The note.
    """
    return pretty_midi.Note(100, pitch, start_step * STEP,
                            (start_step + length_steps) * STEP)


def _grid_midi() -> pretty_midi.PrettyMIDI:
    """Build a 2-bar grid MIDI with guitar, bass and drums tracks.

    The guitar has a quarter, an eighth rest, an eighth, a half note, then
    a note that crosses the bar line (so it must be tied). Bass plays one
    whole note per bar. Drums hit kick + hi-hat together on beat 1.

    Returns:
        The MIDI, named like midicvt's stem tracks.
    """
    pm = pretty_midi.PrettyMIDI(initial_tempo=TEMPO)
    gtr = pretty_midi.Instrument(program=29, name="guitar")
    gtr.notes = [_note(52, 0, 4), _note(55, 6, 2), _note(57, 8, 4),
                 _note(59, 12, 8)]
    bass = pretty_midi.Instrument(program=33, name="bass")
    bass.notes = [_note(40, 0, 16), _note(45, 16, 16)]
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
    drums.notes = [_note(36, 0, 1), _note(42, 0, 1), _note(38, 4, 1)]
    pm.instruments = [gtr, bass, drums]
    return pm


@pytest.fixture
def song(tmp_path: Path) -> gp.Song:
    """Write the test MIDI to .gp5 and parse the file back.

    Parsing the written file (not the in-memory object) proves the bytes
    on disk are a valid Guitar Pro 5 file.

    Args:
        tmp_path: pytest's per-test temp folder.

    Returns:
        The song as read back from disk.
    """
    path = tmp_path / "t.gp5"
    gx.write_gp5(_grid_midi(), path, title="Test Song")
    return gp.parse(str(path))


def _bar_steps(measure: gp.Measure) -> int:
    """Total length of voice 1 in a measure, in sixteenths.

    Args:
        measure: a parsed measure.

    Returns:
        Sum of beat durations, in sixteenths.
    """
    total = 0
    for beat in measure.voices[0].beats:
        base = STEPS_PER_BAR // beat.duration.value
        total += base + base // 2 if beat.duration.isDotted else base
    return total


def test_gp5_has_title_tempo_and_tracks(song: gp.Song) -> None:
    """The file keeps the title, the tempo and one track per stem, with
    drums marked as percussion."""
    assert song.title == "Test Song"
    assert song.tempo == TEMPO
    assert [t.name for t in song.tracks] == ["Guitar", "Bass", "Drums"]
    assert [t.isPercussionTrack for t in song.tracks] == [False, False, True]
    assert len(song.tracks[1].strings) == 4


def test_gp5_every_bar_is_full(song: gp.Song) -> None:
    """Each bar of each track adds up to exactly 4/4, with rests filling
    the gaps, so Guitar Pro shows no broken bars."""
    assert len(song.measureHeaders) == 2
    for track in song.tracks:
        for measure in track.measures:
            assert _bar_steps(measure) == STEPS_PER_BAR


def test_gp5_guitar_plays_the_right_pitches(song: gp.Song) -> None:
    """Reading string tuning + fret back gives the guitar's MIDI pitches
    in order, with the bar-crossing note continued as a tie."""
    track = song.tracks[0]
    played: list[tuple[int, str]] = []
    for measure in track.measures:
        for beat in measure.voices[0].beats:
            for n in beat.notes:
                played.append((track.strings[n.string - 1].value + n.value,
                               n.type.name))
    assert played == [(52, "normal"), (55, "normal"), (57, "normal"),
                      (59, "normal"), (59, "tie")]


def test_gp5_drums_keep_their_midi_keys(song: gp.Song) -> None:
    """Drum hits store the General MIDI key as the fret, and kick +
    hi-hat on the same beat sit on different strings."""
    beats = song.tracks[2].measures[0].voices[0].beats
    first = beats[0].notes
    assert sorted(n.value for n in first) == [36, 42]
    assert len({n.string for n in first}) == 2
    assert any(n.value == 38 for b in beats for n in b.notes)


def test_gp5_tuning_override_is_used(tmp_path: Path) -> None:
    """Asking for Drop D writes a Drop D guitar track."""
    path = tmp_path / "d.gp5"
    gx.write_gp5(_grid_midi(), path, title="D", tuning="dropd")
    guitar = gp.parse(str(path)).tracks[0]
    assert [s.value for s in guitar.strings] == gx.TUNINGS["dropd"]


# ------------------------------------------------- D# tuning and song tuning

def test_dsharp_tunings_match_the_guitarz_collection() -> None:
    """The D# tunings are the ones the ~/gps/D# songs use: every string a
    half step below standard (D# G# C# F# A# D#, bass D# G# C# F#)."""
    assert gx.TUNINGS["dsharp"] == [63, 58, 54, 49, 44, 39]
    assert gx.TUNINGS["bass_dsharp"] == [42, 37, 32, 27]


def test_choose_tuning_dsharp_with_low_dsharp_notes() -> None:
    """A guitar part that keeps hitting D#2 (39) is in D# tuning: that
    note is the open low string there and impossible in standard."""
    assert gx.choose_tuning([39] * 20 + [46, 51] * 40) == "dsharp"


def test_choose_tuning_bass_dsharp() -> None:
    """The same rule on a 4-string bass, one octave lower (D#1 = 27)."""
    assert gx.choose_tuning([27] * 10 + [32] * 100, bass=True) == "bass_dsharp"


def test_choose_tuning_more_low_d_than_low_dsharp_is_drop_d() -> None:
    """When both low notes show up, the more common one wins: a Drop D
    riff with a few D# passing notes stays Drop D."""
    assert gx.choose_tuning([38] * 30 + [39] * 5 + [45] * 100) == "dropd"


def test_fret_chord_dsharp_plays_low_dsharp_open() -> None:
    """In D# tuning, D#2 is the open 6th string."""
    assert gx.fret_chord([39], gx.TUNINGS["dsharp"], hand=0) == [(6, 0)]


def _two_track_midi(guitar_pitch: int | None, bass_pitch: int) -> pretty_midi.PrettyMIDI:
    """Build a 1-bar MIDI with an optional guitar and a bass.

    Args:
        guitar_pitch: pitch the guitar repeats; None for no guitar track.
        bass_pitch: pitch the bass repeats.

    Returns:
        The MIDI.
    """
    pm = pretty_midi.PrettyMIDI(initial_tempo=TEMPO)
    if guitar_pitch is not None:
        g = pretty_midi.Instrument(program=29, name="guitar")
        g.notes = [_note(guitar_pitch, i, 1) for i in range(16)]
        pm.instruments.append(g)
    b = pretty_midi.Instrument(program=33, name="bass")
    b.notes = [_note(bass_pitch, i * 4, 4) for i in range(4)]
    pm.instruments.append(b)
    return pm


def test_song_tuning_follows_the_guitar() -> None:
    """The band tunes together, so the guitar's tuning is the song's,
    even when the bass alone would not show it."""
    assert gx.song_tuning(_two_track_midi(38, 33)) == "dropd"


def test_song_tuning_uses_the_bass_without_a_guitar() -> None:
    """With no guitar track, the bass decides (D#1 = 27 -> D#)."""
    assert gx.song_tuning(_two_track_midi(None, 27)) == "dsharp"


def test_song_tuning_forced_value_is_kept() -> None:
    """A tuning given by the user is used as is."""
    assert gx.song_tuning(_two_track_midi(38, 33), "standard") == "standard"


def test_gp5_bass_follows_the_song_tuning(tmp_path: Path) -> None:
    """In a Drop D song, the bass track is written in bass Drop D too."""
    path = tmp_path / "s.gp5"
    gx.write_gp5(_two_track_midi(38, 33), path, title="S")
    guitar, bass = gp.parse(str(path)).tracks
    assert [s.value for s in guitar.strings] == gx.TUNINGS["dropd"]
    assert [s.value for s in bass.strings] == gx.TUNINGS["bass_dropd"]


def test_tuning_folders_match_the_guitarz_collection() -> None:
    """Folder names are the ones in ~/gps."""
    assert gx.TUNING_FOLDERS == {"standard": "Standard", "dropd": "DropD",
                                 "dsharp": "D#"}


# --------------------------------------------------------------- rights note

def test_gp5_says_who_owns_the_music(song: gp.Song) -> None:
    """Every tab carries the rights note inside the file, so it travels
    with the tab: the music belongs to its original authors, midiCVT
    claims no copyright in it, and the tab is for non-commercial
    academic use."""
    assert "original" in song.copyright and "rights holders" in song.copyright
    notice = " ".join(song.notice)
    assert "claims no copyright" in notice
    assert "non-commercial academic use" in notice
    assert song.artist == ""


# ------------------------------------------------------------ chord names

def _rhythm_lead_midi() -> pretty_midi.PrettyMIDI:
    """Make a sheet MIDI with a Drop D rhythm and a lead track and chord
    names D5 (bar 1) and A#5 (bar 1, beat 3) as text events.

    Returns:
        The MIDI, 120 BPM, so one sixteenth is 0.125 s.
    """
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    rhythm = pretty_midi.Instrument(program=29, name="rhythm guitar")
    for t, pitches in ((0.0, [38, 45, 50]), (1.0, [46, 53, 58]),
                       (2.0, [38, 45, 50])):
        rhythm.notes += [pretty_midi.Note(80, p, t, t + 1.0) for p in pitches]
    lead = pretty_midi.Instrument(program=29, name="lead guitar")
    lead.notes = [pretty_midi.Note(80, 74, 0.0, 0.5)]
    pm.instruments = [rhythm, lead]
    pm.text_events = [pretty_midi.Text("D5", 0.0), pretty_midi.Text("A#5", 1.0)]
    return pm


def _chords(track: gp.Track) -> list[tuple[int, str, list[int]]]:
    """List a track's chord markers as (bar, name, frets string 1 first).

    Args:
        track: a parsed track.

    Returns:
        One entry per beat that carries a chord.
    """
    return [(m.number, b.effect.chord.name, list(b.effect.chord.strings[:6]))
            for m in track.measures for v in m.voices for b in v.beats
            if b.effect.chord]


def test_rhythm_guitar_gets_chord_names(tmp_path: Path) -> None:
    """Each chord change gets a marker on the Rhythm Guitar track with its
    name and a Drop D power-chord diagram: D5 is the three open low
    strings, A#5 is fret 8 on all three; -1 is a string not played."""
    path = tmp_path / "s.gp5"
    gx.write_gp5(_rhythm_lead_midi(), path, title="S", tuning="dropd")
    rhythm, _ = gp.parse(str(path)).tracks
    assert _chords(rhythm) == [(1, "D5", [-1, -1, -1, 0, 0, 0]),
                               (1, "A#5", [-1, -1, -1, 8, 8, 8])]


def test_lead_guitar_gets_no_chord_names(tmp_path: Path) -> None:
    """Only the rhythm part is tagged."""
    path = tmp_path / "s.gp5"
    gx.write_gp5(_rhythm_lead_midi(), path, title="S", tuning="dropd")
    _, lead = gp.parse(str(path)).tracks
    assert _chords(lead) == []


def test_power_chord_shape_in_standard() -> None:
    """In standard tuning a D5 is the A-string shape: fret 5, 7, 7 on
    strings 5, 4, 3 (D3-A3-D4)."""
    assert gx.power_chord_frets("D5", gx.TUNINGS["standard"]) == [-1, -1, 7, 7, 5, -1]


def test_power_chord_shape_high_root() -> None:
    """C5 in Drop D: the lowest C is fret 10 on the 6th string."""
    assert gx.power_chord_frets("C5", gx.TUNINGS["dropd"]) == [-1, -1, -1, 10, 10, 10]


def test_chord_marker_is_a_power_chord(tmp_path: Path) -> None:
    """The marker says what it is: a power chord on its root."""
    path = tmp_path / "s.gp5"
    gx.write_gp5(_rhythm_lead_midi(), path, title="S", tuning="dropd")
    rhythm, _ = gp.parse(str(path)).tracks
    chord = next(b.effect.chord for m in rhythm.measures for v in m.voices
                 for b in v.beats if b.effect.chord)
    assert chord.type == gp.ChordType.power
    assert chord.root.value == 2


# ------------------------------------------------------------------ loudness

def _velocities(track: gp.Track) -> list[int]:
    """Every note velocity of a track, in order (ties included).

    Args:
        track: a parsed track.

    Returns:
        The velocities.
    """
    return [n.velocity for m in track.measures for v in m.voices
            for b in v.beats for n in b.notes]


def _soft_guitar_midi() -> pretty_midi.PrettyMIDI:
    """A distorted guitar that Basic Pitch heard softly, a normal bass and
    drums: the guitar's notes are pp to mp (median p), the bass's mp."""
    pm = _grid_midi()
    gtr, bass, drums = pm.instruments
    for n, vel in zip(gtr.notes, (31, 47, 47, 63)):
        n.velocity = vel
    for n in bass.notes:
        n.velocity = 63
    for n in drums.notes:
        n.velocity = 95
    return pm


def test_every_pitched_track_plays_at_a_normal_loudness(tmp_path: Path) -> None:
    """Basic Pitch hears distorted guitar softly, so its notes come out pp
    and p while the bass is mp: in guitarz the guitar was then almost
    silent next to the bass, even at full volume. Each pitched track is
    leveled so its typical (median) note is mf."""
    path = tmp_path / "s.gp5"
    gx.write_gp5(_soft_guitar_midi(), path, title="S")
    guitar, bass, _ = gp.parse(str(path)).tracks
    for track in (guitar, bass):
        vels = sorted(_velocities(track))
        assert vels[len(vels) // 2] == gx.TRACK_VELOCITY, track.name


def test_leveling_keeps_accents(tmp_path: Path) -> None:
    """Leveling scales a track, it does not flatten it: a note played
    louder than another stays louder."""
    path = tmp_path / "s.gp5"
    gx.write_gp5(_soft_guitar_midi(), path, title="S")
    vels = _velocities(gp.parse(str(path)).tracks[0])
    # pp, p, p, mp in the MIDI (the last one tied over the bar line).
    assert vels[0] < vels[1] == vels[2] < vels[3] == vels[4]


def test_leveling_leaves_drums_and_the_midi_alone(tmp_path: Path) -> None:
    """Drum hits are not leveled (ADTOF gives them one fixed loudness), and
    the caller's MIDI is not changed: split_parts writes it to disk too."""
    pm = _soft_guitar_midi()
    path = tmp_path / "s.gp5"
    gx.write_gp5(pm, path, title="S")
    drums = gp.parse(str(path)).tracks[2]
    assert set(_velocities(drums)) == {95}
    assert [n.velocity for n in pm.instruments[0].notes] == [31, 47, 47, 63]


# ----------------------------------------------------------------- lead zone

#: A solo phrase (A4 B4 C#5 D5 E5) that fits frets 7-15 on the top 3 strings.
SOLO = [69, 71, 73, 74, 76]


def _frets_of(track: gp.Track) -> list[tuple[int, int]]:
    """(string, fret) of every struck note of a track, in order.

    Args:
        track: a parsed track.

    Returns:
        The positions; tied continuations left out.
    """
    return [(n.string, n.value) for m in track.measures for v in m.voices
            for b in v.beats for n in b.notes if n.type != gp.NoteType.tie]


def test_lead_zone_pulls_a_stuck_hand_back_to_the_top_strings() -> None:
    """With the hand left high on the D string (fret 17), today's search
    keeps the solo there. In the lead zone the same notes go to the G, B
    and high E strings at frets 7-15, where the user plays solos."""
    tuning = gx.TUNINGS["standard"]
    hand = 17.0
    for pitch in SOLO:
        (string, fret), = gx.fret_chord([pitch], tuning, hand, zone=gx.LEAD_ZONE_FRETS)
        assert string in gx.LEAD_ZONE_STRINGS, (pitch, string, fret)
        assert gx.LEAD_ZONE_FRETS[0] <= fret <= gx.LEAD_ZONE_FRETS[1], (pitch, string, fret)
        assert tuning[string - 1] + fret == pitch
        hand = gx.hand_after([(string, fret)], hand)


def test_lead_zone_off_keeps_todays_choice() -> None:
    """Without a zone the search is the old one: the stuck hand stays on
    the D string for the first note."""
    tuning = gx.TUNINGS["standard"]
    assert gx.fret_chord([69], tuning, 17.0) == [(4, 19)]
    assert gx.fret_chord([69], tuning, 17.0, zone=None) == [(4, 19)]


def test_lead_zone_still_plays_notes_below_the_zone() -> None:
    """E3 is lower than any note on the top 3 strings: it still gets its
    best place on a lower string, with the right pitch."""
    tuning = gx.TUNINGS["standard"]
    (string, fret), = gx.fret_chord([52], tuning, 10.0, zone=gx.LEAD_ZONE_FRETS)
    assert tuning[string - 1] + fret == 52
    assert string > 3


def _solo_midi() -> pretty_midi.PrettyMIDI:
    """A rhythm guitar playing a low riff and a lead guitar playing a solo
    that starts high on the neck (E5 first, so the greedy hand starts high).

    Returns:
        The MIDI, with tracks named like midicvt's split.
    """
    pm = _grid_midi()
    rhythm = pretty_midi.Instrument(program=29, name="rhythm guitar")
    rhythm.notes = [_note(p, 2 * i, 2) for i, p in enumerate([40, 43, 45, 47, 50, 52])]
    lead = pretty_midi.Instrument(program=29, name="lead guitar")
    lead.notes = [_note(p, 2 * i, 2) for i, p in enumerate([81, *SOLO])]
    pm.instruments = [rhythm, lead]
    return pm


def test_write_gp5_puts_the_lead_in_the_zone(tmp_path: Path) -> None:
    """The Lead Guitar track uses the zone by default: every solo note
    that fits is on G/B/e at frets 7-15."""
    path = tmp_path / "s.gp5"
    gx.write_gp5(_solo_midi(), path, title="S", tuning="standard")
    _, lead = gp.parse(str(path)).tracks
    for string, fret in _frets_of(lead)[1:]:
        assert string in gx.LEAD_ZONE_STRINGS and 7 <= fret <= 15, (string, fret)


def test_lead_zone_leaves_rhythm_alone_and_can_be_turned_off(tmp_path: Path) -> None:
    """Rhythm guitar is fretted the same with or without the zone, and
    lead_zone=None writes the lead the old way."""
    a, b = tmp_path / "a.gp5", tmp_path / "b.gp5"
    gx.write_gp5(_solo_midi(), a, title="S", tuning="standard")
    gx.write_gp5(_solo_midi(), b, title="S", tuning="standard", lead_zone=None)
    ra, _ = gp.parse(str(a)).tracks
    rb, lb = gp.parse(str(b)).tracks
    assert _frets_of(ra) == _frets_of(rb)
    tuning = gx.TUNINGS["standard"]
    hand, old = 0.0, []
    for pitch in [81, *SOLO]:
        frets = gx.fret_chord([pitch], tuning, hand)
        hand = gx.hand_after(frets, hand)
        old += frets
    assert _frets_of(lb) == old


def test_lead_zone_arg_reads_a_fret_range_or_off() -> None:
    """--lead-zone takes LOW-HIGH frets, or "off" for the old fingering."""
    import argparse
    assert gx.lead_zone_arg("7-15") == (7, 15)
    assert gx.lead_zone_arg("off") is None
    for bad in ("15-7", "seven", "0-30", "7"):
        with pytest.raises(argparse.ArgumentTypeError):
            gx.lead_zone_arg(bad)


def test_gp5export_cli_lead_zone_off(tmp_path: Path) -> None:
    """The gp5export command passes --lead-zone through: "off" writes the
    lead the old way, the default writes it in the zone."""
    mid = tmp_path / "s_sheet.mid"
    _solo_midi().write(str(mid))
    on, off = tmp_path / "on.gp5", tmp_path / "off.gp5"
    assert gx.main([str(mid), str(on), "--tuning", "standard"]) == 0
    assert gx.main([str(mid), str(off), "--tuning", "standard", "--lead-zone", "off"]) == 0
    lead_on = _frets_of(gp.parse(str(on)).tracks[1])
    lead_off = _frets_of(gp.parse(str(off)).tracks[1])
    assert lead_on != lead_off
    assert all(s in gx.LEAD_ZONE_STRINGS for s, _ in lead_on[1:])


# ------------------------------------------------------------------ lyrics

def _sung_midi(lyric_times: list[tuple[str, float]]) -> pretty_midi.PrettyMIDI:
    """Make a sheet MIDI with a guitar and a vocal line plus lyric events.

    At 120 BPM a 4/4 bar lasts 2 s, so the vocal notes start at bar 2
    (2.0 s), one every quarter note.

    Args:
        lyric_times: (text, time) MIDI lyric events.

    Returns:
        The MIDI.
    """
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    gtr = pretty_midi.Instrument(program=29, name="guitar")
    gtr.notes = [pretty_midi.Note(80, 45, 0.0, 4.0)]
    voc = pretty_midi.Instrument(program=53, name="vocals")
    voc.notes = [pretty_midi.Note(80, 62 + k, 2.0 + k * 0.5, 2.45 + k * 0.5) for k in range(4)]
    pm.instruments = [gtr, voc]
    pm.lyrics = [pretty_midi.Lyric(t, s) for t, s in lyric_times]
    return pm


def test_gp5_lyrics_ride_on_the_vocals_track(tmp_path: Path) -> None:
    """Guitar Pro gets the text "weath-er-man best", carried by the Vocals
    track, starting at bar 2 where the first sung note is."""
    pm = _sung_midi([("weath-", 2.0), ("er-", 2.5), ("man", 3.0), ("best", 3.5)])
    path = tmp_path / "s.gp5"
    gx.write_gp5(pm, path, title="S", tuning="standard")
    song = gp.parse(str(path))
    vocals = next(t for t in song.tracks if t.name == "Vocals")
    assert song.lyrics.trackChoice == vocals.number
    assert song.lyrics.lines[0].startingMeasure == 2
    assert song.lyrics.lines[0].lyrics == "weath-er-man best"


def test_gp5_lyrics_join_syllables_on_one_beat(tmp_path: Path) -> None:
    """Two syllables on one sung note become one syllable of text, so
    every later word stays on its own note."""
    pm = _sung_midi([("weath-", 2.0), ("er-", 2.06), ("man", 2.5), ("best", 3.0), ("I", 3.5)])
    path = tmp_path / "s.gp5"
    gx.write_gp5(pm, path, title="S", tuning="standard")
    assert gp.parse(str(path)).lyrics.lines[0].lyrics == "weather-man best I"


def test_gp5_without_lyrics_has_an_empty_lyrics_block(tmp_path: Path) -> None:
    """No MIDI lyrics: the lyrics block stays empty."""
    path = tmp_path / "s.gp5"
    gx.write_gp5(_sung_midi([]), path, title="S", tuning="standard")
    assert all(line.lyrics == "" for line in gp.parse(str(path)).lyrics.lines)


def test_gp5_vocals_with_lyrics_have_no_tied_notes(tmp_path: Path) -> None:
    """guitarz's alphaTab gives a syllable to every beat that is not a
    rest, tied beats included (Guitar Pro skips ties), so on Weatherman the
    lyrics ran ahead of the singing. A vocal track with lyrics therefore
    gets a rest where a note would go on as a tie: a note crossing the bar
    line (here 3.5-4.3 s at 120 BPM, bar 2 ends at 4.0 s) stops at the bar
    line, and every reader then counts one note per syllable."""
    pm = _sung_midi([("weath-", 2.0), ("er-", 2.5), ("man", 3.0), ("best", 3.5)])
    pm.instruments[1].notes[-1].end = 4.3
    path = tmp_path / "s.gp5"
    gx.write_gp5(pm, path, title="S", tuning="standard")
    song = gp.parse(str(path))
    vocals = next(t for t in song.tracks if t.name == "Vocals")
    beats = [b for m in vocals.measures for v in m.voices for b in v.beats]
    assert not any(n.type == gp.NoteType.tie for b in beats for n in b.notes)
    assert sum(1 for b in beats if b.notes) == 4


def test_gp5_vocals_without_lyrics_keep_their_ties(tmp_path: Path) -> None:
    """No lyrics: a vocal note crossing the bar line is tied as usual."""
    pm = _sung_midi([])
    pm.instruments[1].notes[-1].end = 4.3
    path = tmp_path / "s.gp5"
    gx.write_gp5(pm, path, title="S", tuning="standard")
    vocals = next(t for t in gp.parse(str(path)).tracks if t.name == "Vocals")
    assert any(n.type == gp.NoteType.tie for m in vocals.measures for v in m.voices
               for b in v.beats for n in b.notes)
