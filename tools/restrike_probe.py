"""Probe: can a note's own-pitch loudness rise tell a real re-pick from a copy?

For each of our notes that follows an earlier note of the same pitch closely
(starts before, or up to GAP s after, the earlier note ends), measure at the
note's own pitch (CQT bin, 3 harmonics) the loudness rise:
    rise = max level in the 60 ms after the start / mean level in the 60 ms before   (dB)
Label from the reference tab: "repeat" when the tab has a note of that pitch at
our note's position (within one 1/16), "copy" when it does not but has that
pitch 2-4 sixteenths earlier (a held note we split). Prints the rise
distribution per label and the best cut.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import notes_eval as ne  # noqa: E402
import midicvt  # noqa: E402

GAP = 0.25
FMIN_MIDI = 36  # C2
HOP = 256
SR = 22050


def cqt_db(name: str) -> np.ndarray:
    """Cached CQT (dB) of the guitar stem: 1 bin per semitone from C2, 7 octaves."""
    cache = ROOT / "out/_raw" / name / "restrike_cqt.npy"
    if cache.exists():
        return np.load(cache)
    import librosa
    y, _ = librosa.load(str(ROOT / f"out/{name}/stems/htdemucs_6s/guitar.wav"), sr=SR, mono=True)
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(FMIN_MIDI),
                           n_bins=84, bins_per_octave=12))
    D = 20 * np.log10(C + 1e-6)
    np.save(cache, D)
    return D


def rise_db(D: np.ndarray, pitch: int, t: float) -> float:
    """Own-pitch loudness rise at time t (fundamental + 2nd + 3rd harmonic)."""
    f = int(t * SR / HOP)
    w = max(2, int(0.06 * SR / HOP))
    vals = []
    for k in (0, 12, 19):
        b = pitch + k - FMIN_MIDI
        if 0 <= b < D.shape[0]:
            before = D[b, max(0, f - w):f].mean() if f > 0 else D[b, 0]
            after = D[b, f:f + w].max()
            vals.append(after - before)
    return float(np.mean(vals)) if vals else 0.0


def main() -> None:
    rows = {"repeat": [], "copy": []}
    for name, d in ne.data():
        D = cqt_db(name)
        notes = ne.notes_for(d)
        o2r = {i: j for j, i in d["pairs"].items()}
        refpos = {}
        for (s, p), _c in d["ref"].items():
            refpos.setdefault(s, set()).add(p)
        last_by_pitch = {}
        for n in sorted(notes, key=lambda n: n[0]):
            prev = last_by_pitch.get(n[2])
            last_by_pitch[n[2]] = n
            if prev is None or n[0] > prev[1] + GAP:
                continue
            s = round(midicvt.sheet_beat(n[0], d["beats"]) * 4)
            j = o2r.get(s // 4)
            if j is None:
                continue
            r = j * 4 + s % 4
            if any(n[2] in refpos.get(r + dd, ()) for dd in (-1, 0, 1)):
                label = "repeat"
            elif any(n[2] in refpos.get(r - dd, ()) for dd in (2, 3, 4)):
                label = "copy"
            else:
                continue
            rows[label].append((rise_db(D, n[2], n[0]), n[0] - prev[1]))
    for label, v in rows.items():
        r = np.array([x[0] for x in v])
        print(f"{label:6} n={len(v):5}  rise dB quartiles {np.round(np.percentile(r, [10, 25, 50, 75, 90]), 1)}")
    print("cut: join when rise < X dB -> share of copies joined / share of real repeats wrongly joined")
    rc = np.array([x[0] for x in rows["copy"]])
    rr = np.array([x[0] for x in rows["repeat"]])
    for x in (0, 1, 2, 3, 4, 5, 6, 8):
        print(f"  X={x:2}: copies joined {np.mean(rc < x):4.0%}   real repeats joined {np.mean(rr < x):4.0%}")
    pickle.dump(rows, open(ROOT / "out/_raw/restrike_rows.pkl", "wb"))


if __name__ == "__main__":
    main()
