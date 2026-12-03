"""Probe: where in the stereo field are the reference's lead vs rhythm notes?

Our raw guitar notes (seconds) are put on our sheet beat grid, matched to
the reference tab's notes (aligned with compare_beats' beat DTW), and
labeled lead or rhythm by the reference track they match. For each note we
measure, at its own frequencies over its first 0.25 s:
  pan   = (L - R) / (L + R)       -1 right ... +1 left
  width = |L - R| / |L + R|       0 centered
Usage: pan_probe.py SONG.mp3 GUITAR.wav RAW_GUITAR.mid OURS.gp5 REF LEADWORDS SCALE
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import compare_beats as cb  # noqa: E402
import midicvt  # noqa: E402

song, wav, raw_mid, ours_gp5, ref_path, lead_words, scale = sys.argv[1:8]
lead_words = lead_words.lower().split(",")
scale = float(scale)

# --- reference notes split by lead / rhythm track
def ref_tracks():
    if ref_path.endswith(".gp"):
        import zipfile
        import xml.etree.ElementTree as ET
        r = ET.fromstring(zipfile.ZipFile(ref_path).read("Content/score.gpif"))
        names = [(t.findtext("Name") or "").strip() for t in r.find("Tracks")]
    else:
        import guitarpro as gp
        names = [t.name for t in gp.parse(ref_path).tracks]
    out = {}
    for k, name in enumerate(names):
        if not any(w in name.lower() for w in ("guitar", "solo")):
            continue
        keep = ["=" + n for j, n in enumerate(names) if j != k]
        notes, _ = (cb.read_gpif if ref_path.endswith(".gp") else cb.read_gp)(ref_path, keep)
        role = "lead" if any(w in name.lower() for w in lead_words) else "rhythm"
        out.setdefault(role, []).extend((p * scale, x) for p, x in notes["guitar"])
    return out

ref = ref_tracks()
ours, _ = cb.read_gp(ours_gp5, [])
pc = lambda p: p % 12
allo = cb.by_beat(ours["guitar"] + ours["bass"], pc)
ref_all, _ = (cb.read_gpif if ref_path.endswith(".gp") else cb.read_gp)(ref_path, ["vocal"])
ref_all = {k: [(p * scale, x) for p, x in v] for k, v in ref_all.items()}
allr = cb.by_beat(ref_all.get("guitar", []) + ref_all.get("bass", []), pc)
pairs = cb.dtw(allo, allr, max(allo) + 1, max(allr) + 1)
o2r = {i: j for j, i in pairs.items()}

# reference note lookup: ref beat -> {(sixteenth, pitch class): role}
look = defaultdict(dict)
for role, notes in ref.items():
    for pos, p in notes:
        s = round(pos * 4)
        look[s // 4][(s % 4, p % 12)] = role

# --- audio
y, sr = sf.read(wav, always_2d=True)
y = librosa.resample(y.T.astype(np.float32), orig_sr=sr, target_sr=22050)
sr, hop, nfft = 22050, 256, 4096
L = np.abs(librosa.stft(y[0], n_fft=nfft, hop_length=hop))
R = np.abs(librosa.stft(y[1], n_fft=nfft, hop_length=hop))
S = np.abs(librosa.stft(y[0] - y[1], n_fft=nfft, hop_length=hop))
M = np.abs(librosa.stft(y[0] + y[1], n_fft=nfft, hop_length=hop))
freqs = librosa.fft_frequencies(sr=sr, n_fft=nfft)
_, beats = midicvt.track_beats(song)

stats = defaultdict(list)
for inst in pretty_midi.PrettyMIDI(raw_mid).instruments:
    for n in inst.notes:
        sb = midicvt.sheet_beat(n.start, beats)
        s = round(sb * 4)
        rb = o2r.get(s // 4)
        if rb is None:
            continue
        role = None
        for d in (0, -1, 1):
            role = look[rb].get(((s % 4) + d, n.pitch % 12))
            if role:
                break
        if not role:
            continue
        a = int(n.start * sr / hop)
        b = max(a + 2, int(min(n.end, n.start + 0.25) * sr / hop))
        f0 = pretty_midi.note_number_to_hz(n.pitch)
        bins = [int(np.argmin(np.abs(freqs - f0 * k))) for k in (1, 2, 3, 4)]
        l, r = L[bins, a:b].sum(), R[bins, a:b].sum()
        stats[role].append(((l - r) / (l + r + 1e-9), S[bins, a:b].sum() / (M[bins, a:b].sum() + 1e-9), n.pitch))

print(song.split("/")[-1])
for role in ("lead", "rhythm"):
    v = stats[role]
    if not v:
        print(f"  {role}: no matched notes")
        continue
    pan = np.array([x[0] for x in v]); w = np.array([x[1] for x in v])
    hist = np.histogram(pan, bins=[-1, -.5, -.2, .2, .5, 1])[0]
    print(f"  {role:6} n={len(v):5}  pan median {np.median(pan):+.2f}  width median {np.median(w):.2f}  "
          f"pan R<-.5|-.5..-.2|center|.2..5|>.5 L: {list(hist)}")
