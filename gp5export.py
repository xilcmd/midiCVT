"""Turn midicvt's beat-grid MIDI into a Guitar Pro 5 (.gp5) file.

Guitar Pro stores music very differently from MIDI. MIDI is a list of
notes with start and end times in seconds. Guitar Pro is a grid: bars,
each bar a row of beats with fixed note values (quarter, eighth, ...),
and every guitar note is a *string and fret*, not a pitch. So this module
does three jobs:

1. Put each note on the sixteenth-note grid and cut lengths into values
   Guitar Pro can write (bar lines split long notes into tied notes).
2. Pick a string and fret for every pitch, keeping the hand near where it
   was so the tab is playable, not just correct.
3. Write the tracks with pyguitarpro, the same library guitarz reads with.

The input must be the *sheet* MIDI that midicvt writes
(``<song>_sheet.mid``): one steady tempo with every note snapped to the
1/16 grid. Each track is a single voice; when notes overlap, a note is cut
where the next one starts. That loses some sustain on chords, but it
keeps every bar valid, which Guitar Pro needs.

Usable as a module (:func:`write_gp5`) or as a command::

    uv run python gp5export.py out/song/song_sheet.mid out/song/song.gp5
"""

from __future__ import annotations

import argparse
import itertools
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

import guitarpro as gp
import pretty_midi

from chordfill import label_root

#: Open-string MIDI pitches, string 1 (the highest) first, as Guitar Pro
#: numbers strings.
TUNINGS: dict[str, list[int]] = {
    "standard": [64, 59, 55, 50, 45, 40],
    "dropd": [64, 59, 55, 50, 45, 38],
    "dsharp": [63, 58, 54, 49, 44, 39],
    "bass": [43, 38, 33, 28],
    "bass_dropd": [43, 38, 33, 26],
    "bass_dsharp": [42, 37, 32, 27],
}

#: Song tunings a user can choose; each guitar tuning has a bass twin.
SONG_TUNINGS = ("standard", "dropd", "dsharp")

#: Song tuning -> folder in the guitarz collection (~/gps).
TUNING_FOLDERS = {"standard": "Standard", "dropd": "DropD", "dsharp": "D#"}

#: Share of a part's notes that must be the low D (or D#) for Drop D (or
#: D#) tuning. See :func:`choose_tuning` for the measurements behind it.
LOW_NOTE_SHARE = 0.03

#: Highest fret used when fingering. 22 fits nearly every electric guitar.
MAX_FRET = 22

#: Sixteenth notes in one 4/4 bar: the grid size.
STEPS_PER_BAR = 16

#: Where the user plays solos: frets 7-15 on the G, B and high E strings
#: (strings numbered from 1 = highest). The Lead Guitar track prefers it.
LEAD_ZONE_FRETS = (7, 15)
LEAD_ZONE_STRINGS = (1, 2, 3)
#: Cost per fret outside the zone, and per string below the zone's strings.
ZONE_FRET_COST = 2.0
ZONE_STRING_COST = 4.0

#: Velocity of a pitched track's typical (median) note: mf in Guitar Pro.
TRACK_VELOCITY = 79

#: Guitar Pro durations, longest first, as (length in sixteenths,
#: (value, dotted)). ``value`` is the Guitar Pro note value: 1 = whole,
#: 4 = quarter, 16 = sixteenth.
_DURATIONS = [
    (16, (1, False)), (12, (2, True)), (8, (2, False)), (6, (4, True)),
    (4, (4, False)), (3, (8, True)), (2, (8, False)), (1, (16, False)),
]

#: MIDI channel for each pitched track (the next channel carries its
#: effects). Channels 9 and 8+1 are left free: 9 is the drum channel.
_CHANNELS = [0, 2, 4, 6, 10, 12, 14]
_DRUM_CHANNEL = 9

#: Rights note written into every tab (Guitar Pro's copyright and notice
#: fields), so it travels with the file. The input recordings belong to
#: the bands that wrote and recorded them; midiCVT only transcribes. The
#: artist field stays empty: midiCVT is not the artist, and the file name
#: does not reliably say who is. See NOTICE.md.
RIGHTS_COPYRIGHT = "Music (c) its original authors and rights holders"
RIGHTS_NOTICE = (
    "Machine transcription made with midiCVT from a recording.",
    "midiCVT claims no copyright in the music.",
    "For non-commercial academic use only.",
)

#: midicvt stem name -> Guitar Pro track name.
_TRACK_NAMES = {"vocals": "Vocals", "bass": "Bass", "drums": "Drums",
                "piano": "Piano", "guitar": "Guitar", "other": "Other",
                "rhythm guitar": "Rhythm Guitar", "lead guitar": "Lead Guitar"}


# ----------------------------------------------------------------- durations

def split_steps(steps: int) -> list[tuple[int, bool]]:
    """Cut a length in sixteenths into Guitar Pro note values.

    Guitar Pro can only write whole, half, quarter, eighth and sixteenth
    notes, plain or dotted. Any other length (5 sixteenths, say) has to be
    two or more values tied together. Taking the longest value that fits
    first gives the fewest beats, and so the easiest tab to read.

    Args:
        steps: length in sixteenth notes, 1 to 16 (one 4/4 bar at most).

    Returns:
        (value, dotted) pairs whose lengths add up to ``steps``.

    Raises:
        ValueError: if ``steps`` is not in 1..16.
    """
    if not 1 <= steps <= STEPS_PER_BAR:
        raise ValueError(f"steps must be 1..{STEPS_PER_BAR}, got {steps}")
    parts: list[tuple[int, bool]] = []
    left = steps
    for size, value in _DURATIONS:
        while left >= size:
            parts.append(value)
            left -= size
    return parts


# ----------------------------------------------------------------- fingering

def _into_range(pitch: int, tuning: list[int]) -> int:
    """Move a pitch by octaves until the instrument can play it.

    A transcribed note can fall outside the neck (bleed from another
    instrument, or a guitar note an octave off). Moving it by octaves keeps
    the note name, so the harmony stays right, instead of dropping it.

    Args:
        pitch: MIDI pitch.
        tuning: open-string pitches of the instrument.

    Returns:
        The pitch, moved into ``min(tuning) .. max(tuning) + MAX_FRET``.
    """
    low, high = min(tuning), max(tuning) + MAX_FRET
    while pitch < low:
        pitch += 12
    while pitch > high:
        pitch -= 12
    return pitch


def _cost(frets: list[int], hand: float) -> float:
    """Score how hard a set of frets is to play from the hand's position.

    Lower is better. A wide stretch is the worst thing (past 4 frets it
    is not playable), then moving the hand far, then playing high up the
    neck. Open strings need no finger, so they add no stretch; but when
    the hand is high up, a small cost stops the search from jumping back
    to open strings for every note.

    Args:
        frets: the fret of each note in the chord (0 = open string).
        hand: the fret the hand is at now.

    Returns:
        The cost.
    """
    fretted = [f for f in frets if f > 0]
    cost = 0.0
    if fretted:
        span = max(fretted) - min(fretted)
        cost += span * 2 + max(0, span - 4) * 10
        cost += abs(sum(fretted) / len(fretted) - hand)
        cost += 0.05 * sum(fretted)
    if hand > 4:
        cost += 0.5 * (len(frets) - len(fretted))
    return cost


def _zone_cost(strings: tuple[int, ...], frets: list[int],
               zone: tuple[int, int] | None) -> float:
    """Extra cost for notes outside the lead zone.

    Without it, a solo that climbs on the D string stays there: each next
    note is closest to the hand on the same string. This pulls notes back
    to :data:`LEAD_ZONE_STRINGS` at frets ``zone``, where the user plays
    solos, as long as the stretch and hand-move costs allow it.

    Args:
        strings: string of each note (1 = highest).
        frets: fret of each note.
        zone: (lowest, highest) fret of the zone; None for no zone.

    Returns:
        The cost; 0 without a zone.
    """
    if zone is None:
        return 0.0
    low, high = zone
    top = max(LEAD_ZONE_STRINGS)
    cost = 0.0
    for s, f in zip(strings, frets):
        cost += ZONE_FRET_COST * (max(0, low - f) + max(0, f - high))
        cost += ZONE_STRING_COST * max(0, s - top)
    return cost


def fret_chord(pitches: list[int], tuning: list[int], hand: float,
               zone: tuple[int, int] | None = None) -> list[tuple[int, int]]:
    """Choose a string and fret for each note of a chord (or one note).

    Every combination of strings is tried (at most 6! = 720 for six
    notes, so this is fast) and the one with the lowest :func:`_cost` wins.
    Each note needs its own string. When there are more notes than strings,
    the lowest note and the highest others are kept, because the bass note
    and the top of the chord matter most to the ear.

    Args:
        pitches: MIDI pitches to play together.
        tuning: open-string pitches, string 1 (highest) first.
        hand: fret the hand is at now; see :func:`hand_after`.
        zone: lead zone frets (see :func:`_zone_cost`); None for none.

    Returns:
        (string, fret) pairs, strings numbered from 1 = highest. Empty if
        ``pitches`` is empty.
    """
    notes = sorted({_into_range(p, tuning) for p in pitches})
    if len(notes) > len(tuning):
        notes = [notes[0]] + notes[-(len(tuning) - 1):]

    while notes:
        best: tuple[float, list[tuple[int, int]]] | None = None
        options = [
            [s for s, open_ in enumerate(tuning, start=1)
             if 0 <= p - open_ <= MAX_FRET]
            for p in notes
        ]
        for strings in itertools.product(*options):
            if len(set(strings)) != len(strings):
                continue
            frets = [p - tuning[s - 1] for p, s in zip(notes, strings)]
            cost = _cost(frets, hand) + _zone_cost(strings, frets, zone)
            if best is None or cost < best[0]:
                best = (cost, list(zip(strings, frets)))
        if best is not None:
            return sorted(best[1])
        # No layout gives every note its own string: drop an inner note.
        notes.pop(len(notes) // 2)
    return []


def hand_after(frets: list[tuple[int, int]], hand: float) -> float:
    """Work out where the hand is after playing a chord.

    Open strings do not move the hand, so only fretted notes count.

    Args:
        frets: the (string, fret) pairs just played.
        hand: where the hand was before.

    Returns:
        The new hand position (mean fret of the fretted notes).
    """
    fretted = [f for _, f in frets if f > 0]
    return sum(fretted) / len(fretted) if fretted else hand


def choose_tuning(pitches: list[int], bass: bool = False) -> str:
    """Pick standard, Drop D or D# tuning from the notes a part plays.

    Standard tuning cannot play below its low E. Drop D tunes only the
    lowest string down to D, so a part that keeps playing that low D is
    in Drop D. D# tuning (all strings a half step down, the ~/gps/D#
    folder) has D# as its open low string, so a part that keeps playing
    that low D# is in D#. When both notes show up, the more common one
    wins. A few such notes are more likely bleed or wrong notes, so a
    tuning needs at least 3 of them and at least :data:`LOW_NOTE_SHARE`
    of the part (3%: standard-tuned reference songs showed 1-1.2% false
    low Ds from octave errors and bass leaking into the guitar stem; real
    Drop D songs showed 4-8.5%).

    An Eb/D# song that never plays its open low string cannot be told
    from standard this way; it comes out as standard, a half step lower.

    Args:
        pitches: MIDI pitches of every note in the part.
        bass: True for a 4-string bass, False for a 6-string guitar.

    Returns:
        A key of :data:`TUNINGS`.
    """
    low_e = TUNINGS["bass" if bass else "standard"][-1]
    low_d = sum(1 for p in pitches if p == low_e - 2)
    low_ds = sum(1 for p in pitches if p == low_e - 1)
    need = max(3, LOW_NOTE_SHARE * len(pitches))
    if max(low_d, low_ds) < need:
        name = "standard"
    else:
        name = "dropd" if low_d >= low_ds else "dsharp"
    if bass:
        return "bass" if name == "standard" else f"bass_{name}"
    return name


def song_tuning(pm: pretty_midi.PrettyMIDI, tuning: str = "auto") -> str:
    """Decide one tuning for the whole song.

    A band tunes together, and the guitarz collection files songs by
    tuning, so the song gets one tuning, not one per track. The guitar
    shows it best (the bass may never play its lowest note); with no
    guitar track, the bass decides.

    Args:
        pm: the sheet MIDI.
        tuning: "auto", or one of :data:`SONG_TUNINGS` to force it.

    Returns:
        One of :data:`SONG_TUNINGS`.

    Raises:
        ValueError: if ``tuning`` is not "auto" or a song tuning.
    """
    if tuning in SONG_TUNINGS:
        return tuning
    if tuning != "auto":
        raise ValueError(f"unknown tuning {tuning!r}")
    by_name = {i.name.lower(): i for i in pm.instruments if not i.is_drum}
    guitar = [n.pitch for name, i in by_name.items() if "guitar" in name
              for n in i.notes]
    if guitar:
        return choose_tuning(guitar)
    if by_name.get("bass") and by_name["bass"].notes:
        return choose_tuning([n.pitch for n in by_name["bass"].notes],
                             bass=True).removeprefix("bass_").replace("bass", "standard")
    return "standard"


# ------------------------------------------------------------- chord names

def _is_drop_tuning(tuning: list[int]) -> bool:
    """Tell if the three lowest strings make a power chord when open.

    In Drop D (D2-A2-D3) one finger across the three low strings plays any
    power chord, which is how players finger it.

    Args:
        tuning: open-string pitches, string 1 (highest) first.

    Returns:
        True for a drop tuning.
    """
    return tuning[-2] - tuning[-1] == 7 and tuning[-3] - tuning[-2] == 5


def power_chord_frets(name: str, tuning: list[int]) -> list[int]:
    """Give the power-chord shape (root, fifth, octave) for a chord name.

    The root is the lowest one the guitar can play, the same note that
    chordfill builds its power chords on. In a drop tuning the shape is
    one finger across the three low strings. Otherwise the root goes on
    the 6th or 5th string, whichever needs the lower fret, with the fifth
    and octave on the next two strings.

    Args:
        name: power-chord name, e.g. "D5", "A#5".
        tuning: open-string pitches, string 1 (highest) first.

    Returns:
        A fret per string, string 1 first; -1 for a string not played.

    Raises:
        ValueError: if the name has no known root.
    """
    pc = label_root(name.removesuffix("5"))
    if pc is None:
        raise ValueError(f"no chord root in {name!r}")
    low = tuning[-1]
    root = low + (pc - low) % 12
    frets = [-1] * len(tuning)
    six, five = len(tuning) - 1, len(tuning) - 2   # list indexes
    start = six   # the root is never under the 6th string
    if not _is_drop_tuning(tuning) and 0 <= root - tuning[five] < root - tuning[six]:
        start = five
    for k, pitch in enumerate((root, root + 7, root + 12)):
        i = start - k
        frets[i] = pitch - tuning[i]
    return frets


def _gp_chord(name: str, tuning: list[int]) -> gp.Chord:
    """Make a Guitar Pro chord marker: the name over a diagram.

    Args:
        name: power-chord name, e.g. "D5".
        tuning: open-string pitches, string 1 (highest) first.

    Returns:
        The chord, for ``beat.effect.chord``.
    """
    frets = power_chord_frets(name, tuning)
    fretted = [f for f in frets if f > 0]
    return gp.Chord(
        len(tuning), name=name, strings=frets,
        firstFret=min(fretted) if fretted else 1,
        sharp="#" in name, root=gp.PitchClass(label_root(name.removesuffix("5"))),
        type=gp.ChordType.power,
        add=False, show=True, newFormat=True,
    )


def _beat_steps(value: int, dotted: bool) -> int:
    """Give a note value's length in sixteenths.

    Args:
        value: Guitar Pro value (1 = whole ... 16 = sixteenth).
        dotted: True for a dotted value.

    Returns:
        Length in sixteenths.
    """
    base = STEPS_PER_BAR // value
    return base + base // 2 if dotted else base


# ---------------------------------------------------------------- grid bars

@dataclass
class Segment:
    """One stretch of one bar: either sounding notes or a rest.

    Attributes:
        steps: length in sixteenths, inside one bar.
        pitches: MIDI pitches sounding; empty for a rest.
        velocity: loudest MIDI velocity among the notes.
        tie: True when this continues notes from the previous segment
            (a note cut by a bar line).
    """

    steps: int
    pitches: list[int]
    velocity: int = 0
    tie: bool = False


def track_gain(inst: pretty_midi.Instrument) -> float:
    """How much to scale a track's velocities so its typical note is mf.

    Basic Pitch gives a note a velocity from how sure it is of it, and it
    is less sure of distorted guitar: a rhythm guitar came out mostly pp
    and p, almost silent next to an mp bass. Scaling each pitched track so
    its median note is :data:`TRACK_VELOCITY` evens the tracks out and
    keeps every accent. Drums keep their velocities (ADTOF gives them one
    fixed value).

    Args:
        inst: one MIDI track.

    Returns:
        The factor; 1.0 for drums and for a track without notes.
    """
    if inst.is_drum or not inst.notes:
        return 1.0
    return TRACK_VELOCITY / statistics.median(n.velocity for n in inst.notes)


def to_segments(inst: pretty_midi.Instrument, step_sec: float,
                bars: int, gain: float = 1.0) -> list[list[Segment]]:
    """Lay one track's notes out as bars of notes and rests.

    Notes that start on the same sixteenth form one chord. A chord lasts
    until its longest note ends or the next chord starts, whichever is
    first (one voice per track). Gaps become rests, and a chord that
    crosses a bar line is split into a note plus a tied continuation.

    Args:
        inst: the track, already on the grid (midicvt's sheet MIDI).
        step_sec: length of one sixteenth note in seconds.
        bars: number of bars to fill; the song length.
        gain: factor for every velocity (see :func:`track_gain`).

    Returns:
        One list of segments per bar; each bar adds up to 16 sixteenths.
    """
    chords: dict[int, list[pretty_midi.Note]] = {}
    for n in inst.notes:
        chords.setdefault(round(n.start / step_sec), []).append(n)
    starts = sorted(chords)
    total = bars * STEPS_PER_BAR

    # (start, end, pitches, velocity) runs over the whole song.
    runs: list[tuple[int, int, list[int], int]] = []
    pos = 0
    for i, start in enumerate(starts):
        if start >= total:
            break
        if start > pos:
            runs.append((pos, start, [], 0))
        notes = chords[start]
        nxt = starts[i + 1] if i + 1 < len(starts) else total
        end = max(round(n.end / step_sec) for n in notes)
        end = max(start + 1, min(end, nxt, total))
        runs.append((start, end, sorted({n.pitch for n in notes}),
                     round(gain * max(n.velocity for n in notes))))
        pos = end
    if pos < total:
        runs.append((pos, total, [], 0))

    out: list[list[Segment]] = [[] for _ in range(bars)]
    for start, end, pitches, vel in runs:
        cut = start
        while cut < end:
            bar = cut // STEPS_PER_BAR
            stop = min(end, (bar + 1) * STEPS_PER_BAR)
            out[bar].append(Segment(stop - cut, pitches, vel,
                                    tie=cut > start and bool(pitches)))
            cut = stop
    return out


# ------------------------------------------------------------------- writing

def _new_song(title: str, tempo: int, bars: int) -> gp.Song:
    """Create an empty 4/4 song with numbered bars and no tracks.

    Same pattern as guitarz's ``scripts/make_samples.py``: bar headers
    must exist before any track, because a new track makes one measure per
    header.

    Args:
        title: song title.
        tempo: quarter notes per minute.
        bars: number of bars.

    Returns:
        The song.
    """
    song = gp.Song(title=title, artist="", tempo=tempo,
                   copyright=RIGHTS_COPYRIGHT, notice=list(RIGHTS_NOTICE))
    song.measureHeaders = []
    song.tracks = []
    for i in range(bars):
        song.addMeasureHeader(gp.MeasureHeader(
            number=i + 1, start=gp.Duration.quarterTime * (1 + 4 * i)))
    return song


def _add_track(song: gp.Song, name: str, tuning: list[int], program: int,
               channel: int, bars: list[list[Segment]], drums: bool,
               chords: dict[int, str] | None = None,
               zone: tuple[int, int] | None = None,
               ties: bool = True) -> None:
    """Append one track and write its bars, fingering as it goes.

    Each segment becomes one or more beats (see :func:`split_steps`); the
    extra beats of a long segment are tied to the first. Pitched notes get
    a string and fret from :func:`fret_chord`, and tied beats reuse the same
    frets, as Guitar Pro requires. Drum hits store the General MIDI key as
    the fret, one hit per string. A chord name goes on the beat that
    starts on or covers its step (the last name wins when two fall in one
    beat), as a marker with a power-chord diagram.

    Args:
        song: the song; its bar headers must exist.
        name: track name.
        tuning: open-string pitches, string 1 first.
        program: General MIDI program (0-based).
        channel: MIDI channel; ignored for drums (always channel 9).
        bars: segments per bar, from :func:`to_segments`.
        drums: True for the percussion track.
        chords: chord names by start step (sixteenths from the song
            start); None or empty for no chord markers.
        zone: lead zone frets for the fingering (see :func:`_zone_cost`);
            None for none.
        ties: False to write a rest where a note would go on as a tied
            beat. Used for a vocal track that carries lyrics: alphaTab
            (guitarz) gives every non-rest beat a syllable, tied ones too.
    """
    midi = gp.MidiChannel(
        channel=_DRUM_CHANNEL if drums else channel,
        effectChannel=_DRUM_CHANNEL if drums else channel + 1,
        instrument=0 if drums else program,
    )
    track = gp.Track(
        song, number=len(song.tracks) + 1, name=name,
        strings=[gp.GuitarString(i + 1, v) for i, v in enumerate(tuning)],
        channel=midi, isPercussionTrack=drums,
    )
    song.tracks.append(track)

    hand = 0.0
    frets: list[tuple[int, int]] = []
    marks = sorted((chords or {}).items())
    pos = 0   # step where the next beat starts
    for measure, segments in zip(track.measures, bars):
        voice = measure.voices[0]
        for seg in segments:
            if seg.pitches and not seg.tie:
                if drums:
                    keys = seg.pitches[: len(tuning)]
                    frets = [(i + 1, k) for i, k in enumerate(keys)]
                else:
                    frets = fret_chord(seg.pitches, tuning, hand, zone)
                    hand = hand_after(frets, hand)
            for k, (value, dotted) in enumerate(split_steps(seg.steps)):
                sounding = bool(seg.pitches) and bool(frets)
                beat = gp.Beat(
                    voice, duration=gp.Duration(value=value, isDotted=dotted),
                    status=gp.BeatStatus.normal if sounding else gp.BeatStatus.rest,
                )
                if sounding:
                    tied = seg.tie or k > 0
                    kind = gp.NoteType.tie if tied and not drums else gp.NoteType.normal
                    if tied and (drums or not ties):
                        # A drum hit does not ring on, and a vocal line with
                        # lyrics must not hold tied beats (alphaTab gives each
                        # one a syllable): rest instead of a tie.
                        beat.status = gp.BeatStatus.rest
                    else:
                        beat.notes = [
                            gp.Note(beat, value=f, string=s, type=kind,
                                    velocity=max(15, min(127, seg.velocity)))
                            for s, f in frets
                        ]
                end = pos + _beat_steps(value, dotted)
                names = [n for step, n in marks if step < end]
                if names:
                    beat.effect.chord = _gp_chord(names[-1], tuning)
                    marks = marks[len(names):]
                pos = end
                voice.beats.append(beat)


def song_lyrics(bars: list[list[Segment]], events: list[pretty_midi.Lyric],
                step_sec: float, track_number: int) -> gp.Lyrics:
    """Build Guitar Pro's lyrics block from MIDI lyric events.

    Guitar Pro gives the syllables of its text, in order, to the sounding
    notes of one track (tied notes and rests skipped), from a starting
    bar on. So each syllable is placed on the sung beat it falls in (the
    latest beat starting at or before it); syllables that share a beat
    are written as one (:func:`lyrics.beat_text`), so every later word
    stays on its own note. The text starts at the bar of the first sung
    beat that has a syllable.

    Args:
        bars: the vocal track's segments, from :func:`to_segments`.
        events: MIDI lyric events (one syllable each, a trailing hyphen
            when the word goes on), on the sheet grid.
        step_sec: length of one sixteenth note in seconds.
        track_number: Guitar Pro number (1-based) of the vocal track.

    Returns:
        The lyrics block; its lines are empty when there are no events.
    """
    import lyrics as ly

    starts = []
    for b, segs in enumerate(bars):
        pos = b * STEPS_PER_BAR
        for seg in segs:
            if seg.pitches and not seg.tie:
                starts.append(pos)
            pos += seg.steps
    per_beat: dict[int, list[str]] = {}
    for e in sorted(events, key=lambda e: e.time):
        step = round(e.time / step_sec)
        k = max((i for i, s in enumerate(starts) if s <= step), default=0)
        if starts:
            per_beat.setdefault(k, []).append(e.text)
    lines = [gp.LyricLine(1, "") for _ in range(5)]
    if per_beat:
        first = min(per_beat)
        texts = [ly.beat_text(per_beat[k]) for k in sorted(per_beat)]
        lines[0] = gp.LyricLine(starts[first] // STEPS_PER_BAR + 1, ly.lyric_text(texts))
    return gp.Lyrics(trackChoice=track_number if per_beat else 0, lines=lines)


def midi_to_song(pm: pretty_midi.PrettyMIDI, title: str,
                 tuning: str = "auto",
                 lead_zone: tuple[int, int] | None = LEAD_ZONE_FRETS) -> gp.Song:
    """Build a Guitar Pro song from midicvt's sheet MIDI.

    The tempo is taken from the MIDI's first tempo. Each MIDI track becomes
    one Guitar Pro track: bass on a 4-string bass, drums on the drum
    channel, everything else (guitar, vocals, piano, other) on a 6-string
    guitar so it shows as tab.

    Args:
        pm: the sheet MIDI (steady tempo, notes on the 1/16 grid).
        title: song title.
        tuning: "auto" (see :func:`song_tuning`) or one of
            :data:`SONG_TUNINGS`. Applies to every pitched track; the bass
            gets the matching bass tuning.
        lead_zone: frets of the zone the Lead Guitar track prefers (see
            :func:`_zone_cost`); None to finger it like the other tracks.

    Returns:
        The song, ready for ``guitarpro.write``.

    Raises:
        ValueError: if ``tuning`` is not "auto" or a song tuning.
    """
    tuning = song_tuning(pm, tuning)
    tempo = round(float(pm.get_tempo_changes()[1][0]))
    step_sec = 60.0 / tempo / 4
    end_steps = max((round(n.end / step_sec) for i in pm.instruments
                     for n in i.notes), default=1)
    bars = max(1, math.ceil(end_steps / STEPS_PER_BAR))

    song = _new_song(title, tempo, bars)
    # Chord names (MIDI text events) go on the rhythm part only.
    names = {i.name.lower() for i in pm.instruments if i.notes}
    rhythm = "rhythm guitar" if "rhythm guitar" in names else "guitar"
    chords = {round(t.time / step_sec): t.text for t in pm.text_events
              if label_root(t.text.removesuffix("5")) is not None}
    channels = iter(_CHANNELS)
    for inst in pm.instruments:
        if not inst.notes:
            continue
        name = _TRACK_NAMES.get(inst.name.lower(), inst.name or "Track")
        is_bass = name == "Bass"
        if inst.is_drum:
            strings = [0] * 6
        elif is_bass:
            strings = TUNINGS["bass" if tuning == "standard" else f"bass_{tuning}"]
        else:
            strings = TUNINGS[tuning]
        segments = to_segments(inst, step_sec, bars, track_gain(inst))
        _add_track(song, name, strings, inst.program,
                   0 if inst.is_drum else next(channels),
                   segments, inst.is_drum,
                   chords if inst.name.lower() == rhythm else None,
                   lead_zone if name == "Lead Guitar" else None,
                   ties=not (name == "Vocals" and pm.lyrics))
        if name == "Vocals" and pm.lyrics:
            # Lyrics (MIDI lyric events) ride on the vocal track's notes.
            song.lyrics = song_lyrics(segments, pm.lyrics, step_sec, len(song.tracks))
    return song


def lead_zone_arg(text: str) -> tuple[int, int] | None:
    """Read a ``--lead-zone`` value: "LOW-HIGH" frets, or "off".

    Args:
        text: the command-line value.

    Returns:
        (low, high), or None for "off".

    Raises:
        argparse.ArgumentTypeError: for anything else, or a range that is
            empty or off the neck.
    """
    if text.strip().lower() == "off":
        return None
    try:
        low, high = (int(x) for x in text.split("-"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not LOW-HIGH or off: {text!r}") from None
    if not 0 <= low <= high <= MAX_FRET:
        raise argparse.ArgumentTypeError(f"frets must be 0 <= LOW <= HIGH <= {MAX_FRET}: {text!r}")
    return low, high


#: Help text shared by every command with --lead-zone.
LEAD_ZONE_HELP = ("frets where Lead Guitar solos are placed, on the G, B and high E "
                  "strings (default 7-15); \"off\" fingers the lead like the rhythm")


def write_gp5(pm: pretty_midi.PrettyMIDI, path: Path, title: str,
              tuning: str = "auto",
              lead_zone: tuple[int, int] | None = LEAD_ZONE_FRETS) -> Path:
    """Write midicvt's sheet MIDI as a Guitar Pro 5 file.

    Args:
        pm: the sheet MIDI (steady tempo, notes on the 1/16 grid).
        path: the .gp5 file to write.
        title: song title stored in the file.
        tuning: see :func:`midi_to_song`.
        lead_zone: see :func:`midi_to_song`.

    Returns:
        ``path``.
    """
    song = midi_to_song(pm, title, tuning, lead_zone)
    gp.write(song, str(path), version=(5, 1, 0))
    return path


def main(argv: list[str] | None = None) -> int:
    """Command line: convert a sheet MIDI file into a .gp5 file.

    Args:
        argv: arguments; ``None`` means ``sys.argv[1:]``.

    Returns:
        Exit code 0.
    """
    ap = argparse.ArgumentParser(description="sheet MIDI -> Guitar Pro 5")
    ap.add_argument("midi", type=Path, help="midicvt's <song>_sheet.mid")
    ap.add_argument("gp5", type=Path, help="output .gp5 file")
    ap.add_argument("--title", default=None, help="song title")
    ap.add_argument("--tuning", choices=("auto", *SONG_TUNINGS),
                    default="auto")
    ap.add_argument("--lead-zone", type=lead_zone_arg, default=LEAD_ZONE_FRETS,
                    metavar="LOW-HIGH|off", help=LEAD_ZONE_HELP)
    args = ap.parse_args(argv)
    title = args.title or args.midi.stem.removesuffix("_sheet")
    write_gp5(pretty_midi.PrettyMIDI(str(args.midi)), args.gp5, title, args.tuning,
              lead_zone=args.lead_zone)
    print(f"wrote {args.gp5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
