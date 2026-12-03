"""Score lead-section settings against the reference tabs, fast.

For each reference song with a lead track, our raw guitar notes
(out/_raw/<song>/midi/guitar.mid: no chord fill, no lead split) are matched
to the reference's notes (beat DTW from compare_beats). A raw note that
matches a reference lead-only note is "truly lead"; one that matches a
rhythm-only note is "truly rhythm". A splitter labels every raw note lead
or rhythm, and per song we get:

  R = share of truly-lead notes the splitter calls lead   (want high)
  F = share of truly-rhythm notes the splitter calls lead (want low)
  J = R - F (Youden's J; 0 = no skill, 1 = perfect)

Slow parts (madmom beats, DTW) are cached in out/_raw/<song>/lead_eval.pkl.
Run without ``python -I`` (it imports midicvt from the project root).
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pretty_midi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import compare_beats as cb  # noqa: E402
import midicvt  # noqa: E402

M = "/mnt/g/iTunes/Music"
#: name, recording, tab, skip words, env settings for the reference roles.
SONGS = [
    ("05 Fly by Night", f"{M}/Rush/Fly By Night/05 Fly by Night.mp3", "/home/drj/gps/rush/fly_by_night.gp3", [], {}),
    ("01 Hells Bells", f"{M}/AC_DC/Back In Black/01 Hells Bells.mp3", "/home/drj/gps/Standard/AC_DC-Hells Bells-07-10-2026.gp", ["Vocals"], {}),
    ("02 Freewill", f"{M}/Rush/Permanent Waves/02 Freewill.mp3", "/home/drj/gps/rush/freewill_2.gp4", [], {"LEAD_WHILE": "Guitar>Rhythm Guitar During Solo"}),
    ("04 Limelight", f"{M}/Rush/Moving Pictures/04 Limelight.mp3", "/home/drj/gps/rush/limelight.gp4", [], {"LEAD": "Alex Lifeson - Solo"}),
    ("2-06 The Wanton Song", f"{M}/Led Zeppelin/Physical Graffiti/2-06 The Wanton Song.mp3", "/home/drj/gps/lz/the_wanton_song.gp3", [], {"LEAD": "Guitar 1"}),
    ("16 La Grange", f"{M}/Compilations/Greatest Hits/16 La Grange.m4a", "/home/drj/gps/Standard/ZZ-TOP_la_grange_4.gp5", [], {"LEAD": "Dist. Guitar 2"}),
]


def load(song):
    """Raw notes, beats, and each note's true role (None if unmatched)."""
    name, rec, tab, skip, envs = song
    cache = ROOT / "out/_raw" / name / "lead_eval.pkl"
    raw = [n for i in pretty_midi.PrettyMIDI(str(ROOT / f"out/_raw/{name}/midi/guitar.mid")).instruments
           for n in i.notes]
    if cache.exists():
        beats, roles = pickle.loads(cache.read_bytes())
        if len(roles) == len(raw):
            return raw, beats, roles
    old = {k: os.environ.get(k) for k in ("LEAD", "LEAD_WHILE")}
    os.environ.update({"LEAD": "", "LEAD_WHILE": ""} | envs)
    try:
        _, beats = midicvt.track_beats(Path(rec))
        ours, _ = cb.read_gp(str(ROOT / f"out/{name}/{name}.gp5"), [])
        reader = cb.read_gpif if tab.endswith(".gp") else cb.read_gp
        ref, _ = reader(tab, skip)
        pc = lambda p: p % 12
        allo = cb.by_beat(ours["guitar"] + ours["bass"], pc)
        allr = cb.by_beat(ref.get("guitar", []) + ref.get("bass", []), pc)
        pairs = cb.dtw(allo, allr, max(allo) + 1, max(allr) + 1)
        o2r = {i: j for j, i in pairs.items()}
        rr = cb.guitar_roles(tab)
        key = lambda pos, p: (round(pos * 4), p % 12)
        lead_k = {key(*n) for n in rr["lead"]}
        rhy_k = {key(*n) for n in rr["rhythm"]}
        look = {k: "lead" for k in lead_k - rhy_k} | {k: "rhythm" for k in rhy_k - lead_k}
        roles = []
        for n in raw:
            s = round(midicvt.sheet_beat(n.start, beats) * 4)
            j = o2r.get(s // 4)
            role = None
            if j is not None:
                for d in (0, -1, 1):
                    role = look.get((j * 4 + s % 4 + d, n.pitch % 12))
                    if role:
                        break
            roles.append(role)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    cache.write_bytes(pickle.dumps((beats, roles)))
    return raw, beats, roles


def score(labels, roles):
    """R, F, J for one song. labels: True = lead, per raw note."""
    lead = [lab for lab, r in zip(labels, roles) if r == "lead"]
    rhy = [lab for lab, r in zip(labels, roles) if r == "rhythm"]
    R = float(np.mean(lead)) if lead else float("nan")
    F = float(np.mean(rhy)) if rhy else float("nan")
    return R, F, R - F


DATA = None


def data():
    global DATA
    if DATA is None:
        DATA = [(s[0], *load(s)) for s in SONGS]
    return DATA


def evaluate(splitter, verbose=False):
    """splitter(notes, beats) -> list of bools (lead). Returns mean J."""
    js = []
    for name, raw, beats, roles in data():
        labels = splitter(raw, beats)
        R, F, J = score(labels, roles)
        js.append(J)
        if verbose:
            n_lead = sum(r == "lead" for r in roles)
            print(f"  {name:22} truly-lead notes {n_lead:4}  R {R:4.0%}  F {F:4.0%}  J {J:+.2f}")
    return float(np.nanmean(js)), js


def today(raw, beats, **kw):
    """The current rule: find_lead_sections + notes >= min_pitch in sections."""
    import split_parts
    inst = pretty_midi.Instrument(program=29, name="guitar")
    inst.notes = raw
    min_pitch = kw.pop("min_pitch", split_parts.DEFAULT_MIN_PITCH)
    secs = split_parts.find_lead_sections(inst, beats, min_pitch=min_pitch, **kw)
    out = []
    for n in raw:
        b = midicvt.sheet_bar(n.start, beats)
        out.append(any(a <= b <= c for a, c in secs) and n.pitch >= min_pitch)
    return out


if __name__ == "__main__":
    print("today's settings:")
    mean, _ = evaluate(today, verbose=True)
    print(f"  mean J {mean:+.2f}")
