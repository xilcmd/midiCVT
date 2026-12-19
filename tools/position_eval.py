"""Score where gp5export puts lead notes against where real players put them.

The pitches come from the reference tab itself, so this measures only the
fingering (string and fret choice), not the transcription. For each lead
track of a reference tab, its notes are grouped into beats in written order,
fretted again with :func:`gp5export.fret_chord` on the tab's own tuning, and
compared note by note with the tab:

  same string = our string equals the player's      (want high)
  zone        = share of notes in the lead zone     (G/B/e strings, frets 7-15)

The "players" row shows how often the real tabs sit in that zone.

Usage (from the project root): .venv/bin/python tools/position_eval.py [zone]
where zone is "off" or "LOW-HIGH" (default: gp5export's default).
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import guitarpro as gp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gp5export as gx

#: reference tab, lead track names (exact) or indexes.
SONGS = [
    ("Fly by Night", "/home/drj/gps/rush/fly_by_night.gp3", ["Guitar Solo"]),
    ("Hells Bells", "/home/drj/gps/Standard/AC_DC-Hells Bells-07-10-2026.gp", [2]),
    ("Limelight", "/home/drj/gps/rush/limelight.gp4", ["Alex Lifeson - Solo"]),
    ("The Ocean", "/home/drj/gps/lz/the_ocean_3.gp4", ["Guitar 2", "Guitar 3"]),
    ("The Wanton Song", "/home/drj/gps/lz/the_wanton_song.gp3", ["Guitar 1"]),
    ("La Grange", "/home/drj/gps/Standard/ZZ-TOP_la_grange_4.gp5", ["Dist. Guitar 2"]),
]

Beat = list[tuple[int, int, int]]  # (pitch, string 1 = highest, fret)


def _wanted(k: int, name: str, picks: list) -> bool:
    """True if track k (named name) is one of the picked lead tracks."""
    return k in picks or name in picks


def read_gp(path: str, picks: list) -> list[tuple[list[int], list[Beat]]]:
    """GP3-5 lead tracks: (tuning high->low, beats of (pitch, string, fret))."""
    out = []
    for k, t in enumerate(gp.parse(path).tracks):
        if not _wanted(k, t.name, picks):
            continue
        tuning = [s.value for s in t.strings]
        beats = []
        for m in t.measures:
            for b in m.voices[0].beats:
                notes = [(tuning[n.string - 1] + n.value, n.string, n.value) for n in b.notes
                         if n.type not in (gp.NoteType.tie, gp.NoteType.dead)]
                if notes:
                    beats.append(notes)
        out.append((tuning, beats))
    return out


def read_gpif(path: str, picks: list) -> list[tuple[list[int], list[Beat]]]:
    """GP7 lead tracks, same shape as :func:`read_gp` (first voice only)."""
    r = ET.fromstring(zipfile.ZipFile(path).read("Content/score.gpif"))
    bars = {b.get("id"): b for b in r.find("Bars")}
    voices = {v.get("id"): v for v in r.find("Voices")}
    beats = {b.get("id"): b for b in r.find("Beats")}
    notes = {n.get("id"): n for n in r.find("Notes")}
    tracks = list(r.find("Tracks"))
    out = []
    for k, t in enumerate(tracks):
        name = (t.findtext("Name") or "").strip()
        if not _wanted(k, name, picks):
            continue
        low_first = [int(p) for p in t.find(".//Property[@name='Tuning']/Pitches").text.split()]
        tuning = low_first[::-1]
        seq = []
        for m in r.find("MasterBars"):
            vid = bars[m.findtext("Bars").split()[k]].findtext("Voices").split()[0]
            if vid == "-1":
                continue
            for beid in voices[vid].findtext("Beats").split():
                got = []
                for nid in (beats[beid].findtext("Notes") or "").split():
                    n = notes[nid]
                    tie = n.find("Tie")
                    if tie is not None and tie.get("destination") == "true":
                        continue
                    s = int(n.find(".//Property[@name='String']/String").text)
                    f = int(n.find(".//Property[@name='Fret']/Fret").text)
                    string = len(tuning) - s
                    got.append((tuning[string - 1] + f, string, f))
                if got:
                    seq.append(got)
        out.append((tuning, seq))
    return out


def in_zone(string: int, fret: int, zone: tuple[int, int] | None) -> bool:
    """True if a (string, fret) sits in the lead zone (default zone if None)."""
    low, high = zone or gx.LEAD_ZONE_FRETS
    return string in gx.LEAD_ZONE_STRINGS and low <= fret <= high


def evaluate(zone: tuple[int, int] | None) -> None:
    """Print same-string and zone shares per song and in total."""
    tot = {"n": 0, "same": 0, "ours": 0, "theirs": 0}
    print(f"zone: {zone or 'off'}")
    print(f"{'song':16s} {'notes':>6s} {'same string':>12s} {'ours in zone':>13s} {'players in zone':>16s}")
    for name, path, picks in SONGS:
        reader = read_gpif if path.endswith(".gp") else read_gp
        row = {"n": 0, "same": 0, "ours": 0, "theirs": 0}
        for tuning, seq in reader(path, picks):
            hand = 0.0
            for beat in seq:
                ours = gx.fret_chord([p for p, _, _ in beat], tuning, hand, zone=zone)
                hand = gx.hand_after(ours, hand)
                by_pitch = {tuning[s - 1] + f: (s, f) for s, f in ours}
                for p, s, f in beat:
                    row["n"] += 1
                    row["theirs"] += in_zone(s, f, None)
                    if p in by_pitch:
                        os_, of = by_pitch[p]
                        row["same"] += os_ == s
                        row["ours"] += in_zone(os_, of, None)
        for key in tot:
            tot[key] += row[key]
        _print(name, row)
    _print("TOTAL", tot)


def _print(name: str, row: dict) -> None:
    """One result line."""
    n = max(row["n"], 1)
    print(f"{name:16s} {row['n']:6d} {row['same'] / n:12.1%} {row['ours'] / n:13.1%} {row['theirs'] / n:16.1%}")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    if arg == "off":
        evaluate(None)
    else:
        lo, hi = map(int, (arg or "-".join(map(str, gx.LEAD_ZONE_FRETS))).split("-"))
        evaluate((lo, hi))
