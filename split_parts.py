"""Split a solo out of a shared stem into its own track.

Demucs makes one guitar stem, so a rhythm part and a solo played over it
end up in one MIDI track, and in one tab staff. In the bars where the
solo is, its notes are mostly higher than the rhythm part, so a pitch
line separates them well: in the chosen bars, notes at or above
``--min-pitch`` go to a new "lead guitar" track; everything else stays in
"rhythm guitar".

House convention (rock songs): the pitch line is C#4, and with no
``--bars`` the solo bars are found automatically by
:func:`find_lead_sections`. midicvt applies the same convention on every
run unless given ``--no-lead-split``.

The split is done on the real-time MIDI, then the sheet MIDI and the .gp5
are rebuilt from it with midicvt's own grid code, so every output agrees.
Bar numbers are the sheet's (as shown in MuseScore, the .gp5 and
guitarz). The first run saves each file it changes as ``*.orig.mid`` /
``*.orig.gp5``, and every run starts from those originals, so trying
other bars or another pitch never stacks splits on top of each other.

Example (auto-detect the solo bars, split at C#4)::

    uv run python split_parts.py "out/08 Till We Say Goodbye" \\
        --song "/mnt/g/.../08 Till We Say Goodbye.mp3"

Add ``--bars 33-50`` (repeatable) to name the bars yourself.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pretty_midi

import midicvt
from gp5export import (
    LEAD_ZONE_FRETS,
    LEAD_ZONE_HELP,
    TUNING_FOLDERS,
    lead_zone_arg,
    song_tuning,
    write_gp5,
)

#: House rule: guitar notes from C#4 (MIDI 61) up are lead, in lead bars.
DEFAULT_MIN_PITCH = 61


def find_lead_sections(inst: pretty_midi.Instrument, beats: np.ndarray,
                       min_pitch: int = DEFAULT_MIN_PITCH, window: int = 2,
                       threshold: float = 0.40, min_bars: int = 3,
                       pad: int = 1) -> list[tuple[int, int]]:
    """Find the bars where a guitar track plays a lead line (a solo).

    In a rhythm part, only a few notes reach C#4 and up (the top of a
    chord). Under a solo, about half or more do. So each bar gets the share
    of its notes at ``min_pitch`` and up, averaged over ``window`` bars
    (so one busy or empty bar does not break a section). Runs of at least
    ``min_bars`` bars at ``threshold`` or more are lead sections, widened
    by ``pad`` bars on each side because the averaging blurs the edges.
    Widening is safe: in a lead section only the high notes move.

    The defaults were tuned (2026-12-01, ``tools/lead_eval.py``) on six
    reference tabs with separate lead tracks, scoring how many true lead
    notes land in Lead Guitar minus how many true rhythm notes do: mean
    +0.40, up from +0.31 with the first settings (6-bar window, 45%,
    4 bars), which diluted short solo phrases. They still find the three
    lead sections the user confirmed on "08 Till We Say Goodbye" (3% of
    the notes outside them marked lead).

    Args:
        inst: the real-time guitar track.
        beats: tracked beat times of the song.
        min_pitch: lowest MIDI pitch that counts as lead.
        window: bars to average over.
        threshold: share of high notes that marks lead (0..1).
        min_bars: shortest section kept; shorter runs are fills.
        pad: bars added at each end of a section.

    Returns:
        (first bar, last bar) sheet bar pairs, in order; empty if none.
    """
    if not inst.notes:
        return []
    bars = [midicvt.sheet_bar(n.start, beats) for n in inst.notes]
    size = max(bars) + 2
    high = np.zeros(size)
    total = np.zeros(size)
    for bar, n in zip(bars, inst.notes):
        total[bar] += 1
        high[bar] += n.pitch >= min_pitch
    k = np.ones(window)
    share = np.convolve(high, k, "same") / np.maximum(np.convolve(total, k, "same"), 1)

    sections: list[tuple[int, int]] = []
    start = None
    for bar in range(1, size + 1):
        on = bar < size and share[bar] >= threshold
        if on and start is None:
            start = bar
        elif not on and start is not None:
            if bar - start >= min_bars:
                sections.append((max(1, start - pad), bar - 1 + pad))
            start = None
    return sections


def parse_bars(text: str) -> tuple[int, int]:
    """Read a bar range such as "33-50" (both ends included) or "7".

    Args:
        text: the range as typed.

    Returns:
        (first bar, last bar).

    Raises:
        ValueError: if it is not a range of bar numbers from 1 upward, or
            the last bar is before the first.
    """
    parts = [p.strip() for p in text.split("-")]
    if len(parts) == 1:
        parts *= 2
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"bad bar range {text!r}; use e.g. 33-50")
    first, last = int(parts[0]), int(parts[1])
    if first < 1 or last < first:
        raise ValueError(f"bad bar range {text!r}")
    return first, last


def parse_pitch(text: str) -> int:
    """Read a pitch as a note name (D4, C#5, Bb3) or a MIDI number (62).

    Args:
        text: the pitch as typed. Middle C is C4 = 60.

    Returns:
        The MIDI pitch.

    Raises:
        ValueError: if it is neither a note name nor a number.
    """
    text = text.strip()
    if text.isdigit():
        return int(text)
    return int(pretty_midi.note_name_to_number(text))


def split_instrument(inst: pretty_midi.Instrument, beats: np.ndarray,
                     ranges: list[tuple[int, int]], min_pitch: int,
                     ) -> tuple[pretty_midi.Instrument, pretty_midi.Instrument]:
    """Split one real-time track into rhythm and lead.

    A note goes to the lead when its sheet bar (see ``midicvt.sheet_bar``)
    is in one of the ranges and its pitch is ``min_pitch`` or higher. Both
    new tracks keep the source track's instrument sound (program).

    Args:
        inst: the real-time track, e.g. the guitar stem's MIDI.
        beats: tracked beat times of the song.
        ranges: (first, last) sheet bars, both included.
        min_pitch: lowest MIDI pitch that counts as lead.

    Returns:
        (rhythm track, lead track).
    """
    rhythm = pretty_midi.Instrument(program=inst.program, name="rhythm guitar")
    lead = pretty_midi.Instrument(program=inst.program, name="lead guitar")
    for n in inst.notes:
        bar = midicvt.sheet_bar(n.start, beats)
        in_solo = any(a <= bar <= b for a, b in ranges)
        (lead if in_solo and n.pitch >= min_pitch else rhythm).notes.append(n)
    return rhythm, lead


def _joined(pm: pretty_midi.PrettyMIDI, track: str) -> pretty_midi.PrettyMIDI:
    """Join an earlier rhythm/lead split back into one track, in place.

    A full midicvt run splits the guitar already ("rhythm guitar" and
    "lead guitar"). To split again with other bars, the two are joined
    into one track named ``track`` at the rhythm track's place first.
    A file with no such split is returned unchanged.

    Args:
        pm: the MIDI to fix.
        track: the stem's track name, e.g. "guitar".

    Returns:
        ``pm``.
    """
    names = [i.name for i in pm.instruments]
    r, ld = f"rhythm {track}", f"lead {track}"
    if track in names or r not in names:
        return pm
    rhythm = pm.instruments[names.index(r)]
    one = pretty_midi.Instrument(program=rhythm.program, name=track)
    for i in pm.instruments:
        if i.name in (r, ld):
            one.notes.extend(i.notes)
    one.notes.sort(key=lambda n: (n.start, n.pitch))
    out = []
    for i in pm.instruments:
        if i.name == r:
            out.append(one)
        elif i.name != ld:
            out.append(i)
    pm.instruments = out
    return pm


def _from_backup(path: Path) -> Path:
    """Save a file's first version as ``<name>.orig<ext>`` and return it.

    Args:
        path: a file that is about to be rewritten.

    Returns:
        Path of the backup, which holds the original content.
    """
    orig = path.with_name(f"{path.stem}.orig{path.suffix}")
    if not orig.exists():
        shutil.copy2(path, orig)
    return orig


def _split_midi(src: Path, dest: Path, track: str, beats: np.ndarray,
                ranges: list[tuple[int, int]], min_pitch: int) -> pretty_midi.PrettyMIDI:
    """Read a MIDI file, split its named track in place, and write it.

    The two new tracks take the old track's place in the track order.

    Args:
        src: file to read (the backup).
        dest: file to write.
        track: name of the track to split, e.g. "guitar".
        beats: tracked beat times of the song.
        ranges: (first, last) sheet bars.
        min_pitch: lowest MIDI pitch that counts as lead.

    Returns:
        The written MIDI.

    Raises:
        SystemExit: if the file has no track with that name.
    """
    pm = _joined(pretty_midi.PrettyMIDI(str(src)), track)
    names = [i.name for i in pm.instruments]
    if track not in names:
        raise SystemExit(f"{src.name}: no track named {track!r} (has {names})")
    out: list[pretty_midi.Instrument] = []
    for inst in pm.instruments:
        out.extend(split_instrument(inst, beats, ranges, min_pitch)
                   if inst.name == track else [inst])
    pm.instruments = out
    pm.write(str(dest))
    return pm


def main(argv: list[str] | None = None) -> int:
    """Command line: split a track in a midicvt output folder.

    Args:
        argv: arguments; ``None`` means ``sys.argv[1:]``.

    Returns:
        Exit code 0.
    """
    ap = argparse.ArgumentParser(description="split a solo out of a stem's track")
    ap.add_argument("out_dir", type=Path, help="midicvt output folder, out/<song>")
    ap.add_argument("--song", type=Path, required=True,
                    help="the original audio file (for the beat grid)")
    ap.add_argument("--bars", action="append", type=parse_bars, default=None,
                    help="solo bars, e.g. 33-50; repeat for more ranges "
                         "(default: find them automatically)")
    ap.add_argument("--min-pitch", type=parse_pitch, default=DEFAULT_MIN_PITCH,
                    help="lowest lead note (default C#4 = MIDI 61)")
    ap.add_argument("--track", default="guitar", help="track to split (default guitar)")
    ap.add_argument("--tuning", choices=("auto", *TUNING_FOLDERS), default="auto")
    ap.add_argument("--lead-zone", type=lead_zone_arg, default=LEAD_ZONE_FRETS,
                    metavar="LOW-HIGH|off", help=LEAD_ZONE_HELP)
    ap.add_argument("--gps", type=Path, default=None,
                    help="guitarz collection root: copy the .gp5 into its tuning folder")
    args = ap.parse_args(argv)

    d = args.out_dir.resolve()
    name = d.name
    song_mid = d / f"{name}.mid"
    stem_mid = d / "midi" / f"{args.track}.mid"
    for p in (d / f"{name}_sheet.mid", d / f"{name}.gp5"):
        if p.exists():
            _from_backup(p)

    _, beats = midicvt.track_beats(args.song)
    tempo = pretty_midi.PrettyMIDI(str(song_mid)).get_tempo_changes()[1][0]
    if not args.bars:
        orig = _joined(pretty_midi.PrettyMIDI(str(_from_backup(song_mid))), args.track)
        src = next((i for i in orig.instruments if i.name == args.track), None)
        args.bars = find_lead_sections(src, beats, args.min_pitch) if src else []
        if not args.bars:
            raise SystemExit("no lead sections found; give --bars")
        print("lead sections found: " + ", ".join(f"{a}-{b}" for a, b in args.bars))
    combined = _split_midi(_from_backup(song_mid), song_mid, args.track, beats,
                           args.bars, args.min_pitch)
    if stem_mid.exists():
        _split_midi(_from_backup(stem_mid), stem_mid, args.track, beats,
                    args.bars, args.min_pitch)

    sheet = midicvt.to_grid(combined, beats, round(float(tempo)))
    sheet.write(str(d / f"{name}_sheet.mid"))
    tuning = song_tuning(sheet, args.tuning)
    gp5 = write_gp5(sheet, d / f"{name}.gp5", name, tuning, lead_zone=args.lead_zone)
    lead = next(i for i in combined.instruments if i.name == "lead guitar")
    print(f"lead guitar: {len(lead.notes)} notes; tuning {TUNING_FOLDERS[tuning]}")
    print(f"updated: {song_mid.name}, {name}_sheet.mid, {gp5.name}"
          + (f", midi/{stem_mid.name}" if stem_mid.exists() else ""))
    if args.gps:
        dest = args.gps.expanduser().resolve() / TUNING_FOLDERS[tuning]
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(gp5, dest / gp5.name)
        # The beats did not change, so the beat map and stems still fit.
        midicvt.copy_companion([d / f"{name}.sync.json", d / f"{name}.stems"], dest)
        print(f"copied tab to {dest / gp5.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
