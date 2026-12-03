"""Score Basic Pitch guitar settings against the reference tabs, fast.

Basic Pitch's model output (note/onset/contour activations) does not depend
on the thresholds, so it is computed once per song and cached; each trial
only re-runs note creation (model_output_to_notes) plus copies of the
pipeline's clean-up (bleed gate, onset snap, restrike merge) using cached
loudness and attack times. Notes are placed on our sheet grid and matched
to the reference tab's guitar notes (any guitar track) through the beat
DTW, exact pitch, within one 1/16:

  precision = our notes that match a reference note   ("right")
  recall    = reference notes that one of ours matches ("found")

Only beats that the DTW aligned count. Caches: out/_raw/<song>/notes_eval_*.
Run without ``python -I``.
"""

from __future__ import annotations

import pickle
import sys
from collections import Counter
from pathlib import Path

import librosa.core.audio  # noqa: F401  (must come before basic_pitch: see CLAUDE.md)
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import compare_beats as cb  # noqa: E402
import midicvt  # noqa: E402

M = "/mnt/g/iTunes/Music"
#: name, recording, tab, skip words. (The Ocean and Higher left out: they
#: do not align; see FIDELITY.md.)
SONGS = [
    ("05 Fly by Night", f"{M}/Rush/Fly By Night/05 Fly by Night.mp3", "/home/drj/gps/rush/fly_by_night.gp3", []),
    ("01 Hells Bells", f"{M}/AC_DC/Back In Black/01 Hells Bells.mp3", "/home/drj/gps/Standard/AC_DC-Hells Bells-07-10-2026.gp", ["Vocals"]),
    ("02 Freewill", f"{M}/Rush/Permanent Waves/02 Freewill.mp3", "/home/drj/gps/rush/freewill_2.gp4", []),
    ("04 Limelight", f"{M}/Rush/Moving Pictures/04 Limelight.mp3", "/home/drj/gps/rush/limelight.gp4", []),
    ("03 Red Sector 'A'", f"{M}/Rush/Grace Under Pressure/03 Red Sector 'A'.mp3", "/home/drj/gps/rush/red_sector_a.gp3", ["=Geddy"]),
    ("2-06 The Wanton Song", f"{M}/Led Zeppelin/Physical Graffiti/2-06 The Wanton Song.mp3", "/home/drj/gps/lz/the_wanton_song.gp3", []),
    ("16 La Grange", f"{M}/Compilations/Greatest Hits/16 La Grange.m4a", "/home/drj/gps/Standard/ZZ-TOP_la_grange_4.gp5", []),
]

FFT_HOP, AUDIO_SR = 256, 22050  # basic_pitch constants


def prepare(song):
    """Cached per-song data: model output, beats, alignment, audio facts."""
    name, rec, tab, skip = song
    # Pickle cache: written and read only by this script, on this machine.
    cache = ROOT / "out/_raw" / name / "notes_eval.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
    from basic_pitch.inference import run_inference

    wav = ROOT / f"out/{name}/stems/htdemucs_6s/guitar.wav"
    model_output = run_inference(str(wav), build_icassp_2022_model_path(FilenameSuffix.onnx))
    _, beats = midicvt.track_beats(Path(rec))
    ours, _ = cb.read_gp(str(ROOT / f"out/{name}/{name}.gp5"), [])
    ref, _ = (cb.read_gpif if tab.endswith(".gp") else cb.read_gp)(tab, skip)
    pc = lambda p: p % 12
    allo = cb.by_beat(ours["guitar"] + ours["bass"], pc)
    allr = cb.by_beat(ref.get("guitar", []) + ref.get("bass", []), pc)
    pairs = cb.dtw(allo, allr, max(allo) + 1, max(allr) + 1)
    ref_notes = Counter((round(pos * 4), p) for pos, p in ref.get("guitar", []))
    import librosa as lr
    y, sr = lr.load(str(wav), sr=22050, mono=True)
    rms = lr.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    db = 20 * np.log10(rms + 1e-9)
    attacks = lr.onset.onset_detect(y=y, sr=sr, units="time", backtrack=True, delta=0.2)
    data = dict(model_output=model_output, beats=beats, pairs=pairs, ref=ref_notes, db=db, attacks=attacks)
    cache.write_bytes(pickle.dumps(data))
    return data


def notes_for(d, onset=0.55, frame=0.3, min_ms=70, min_vel=0, gate=True, snap=True, merge=True,
              melodia=True, shift_ms=0.0):
    """Guitar notes as the pipeline would write them (before chord fill).

    Returns a list of (start, end, pitch, velocity).
    """
    import basic_pitch.note_creation as nc
    s = midicvt.PITCHED["guitar"]
    min_len = int(np.round(min_ms / 1000 * (AUDIO_SR / FFT_HOP)))
    _, events = nc.model_output_to_notes(
        d["model_output"], onset_thresh=onset, frame_thresh=frame, min_note_len=min_len,
        min_freq=s.min_hz, max_freq=s.max_hz, multiple_pitch_bends=False, melodia_trick=melodia)
    notes = [[float(a), float(b), int(p), int(round(127 * amp))] for a, b, p, amp, _ in events]
    notes = [n for n in notes if n[3] >= min_vel]
    if gate:  # copy of midicvt.gate_notes
        db = d["db"]
        limit = max(float(np.percentile(db, 95)) - midicvt.GATE_REL_DB, midicvt.GATE_FLOOR_DB)
        kept = []
        for n in notes:
            a = int(n[0] * 22050 / 512)
            b = max(a + 2, int(min(n[1], n[0] + 0.3) * 22050 / 512))
            if a < len(db) and float(db[a:b].max()) >= limit:
                kept.append(n)
        notes = kept
    att = d["attacks"]
    if snap:  # copy of midicvt.snap_onsets
        for n in notes:
            near = att[(att >= n[0] - 0.25) & (att <= n[0] + 0.03)]
            if near.size and abs(near[-1] - n[0]) > 0.005 and near[-1] < n[1]:
                n[0] = float(near[-1])
    notes.sort(key=lambda n: (n[0], n[2]))
    if merge:  # copy of midicvt.merge_restrikes
        kept, sounding = [], {}
        for n in notes:
            held = sounding.get(n[2])
            attacked = bool(np.any(np.abs(att - n[0]) <= 0.05))
            if held is not None and held[1] > n[0] and not attacked:
                held[1] = max(held[1], n[1])
                continue
            kept.append(n)
            sounding[n[2]] = n
        notes = kept
    if shift_ms:
        for n in notes:
            n[0] = max(0.0, n[0] - shift_ms / 1000)
    return notes


def score(d, notes):
    """(precision, recall, our counted notes, reference counted notes)."""
    o2r = {i: j for j, i in d["pairs"].items()}
    ref = d["ref"]
    aligned_ref_beats = set(d["pairs"])
    ref_total = sum(c for (s, _), c in ref.items() if s // 4 in aligned_ref_beats)
    left = Counter(ref)
    hit = counted = 0
    for n in notes:
        s = round(midicvt.sheet_beat(n[0], d["beats"]) * 4)
        j = o2r.get(s // 4)
        if j is None:
            continue
        counted += 1
        r = j * 4 + s % 4
        for dd in (0, -1, 1):
            if left[(r + dd, n[2])] > 0:
                left[(r + dd, n[2])] -= 1
                hit += 1
                break
    return hit / max(counted, 1), hit / max(ref_total, 1), counted, ref_total


DATA = None


def data():
    global DATA
    if DATA is None:
        DATA = [(s[0], prepare(s)) for s in SONGS]
    return DATA


def evaluate(verbose=False, **kw):
    """Mean precision, recall and F1 over the songs for these settings."""
    P, R = [], []
    for name, d in data():
        p, r, n_o, n_r = score(d, notes_for(d, **kw))
        P.append(p); R.append(r)
        if verbose:
            print(f"  {name:22} right {p:4.0%}  found {r:4.0%}  (ours {n_o}, ref {n_r})")
    p, r = float(np.mean(P)), float(np.mean(R))
    return p, r, 2 * p * r / max(p + r, 1e-9)


if __name__ == "__main__":
    print("today's guitar settings (onset 0.55, frame 0.30, 70 ms):")
    p, r, f = evaluate(verbose=True)
    print(f"  mean right {p:.0%}  found {r:.0%}  F1 {f:.3f}")
