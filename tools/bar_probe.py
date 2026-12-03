"""Prototype: which per-bar measure separates lead bars from rhythm bars?

Per guitar note (raw Basic Pitch notes): pan and width at its own
frequencies. The song's "rhythm spot" is the median pan/width of all
notes; a note is off-spot when it is far from that spot (distance in
units of the spread, MAD-based). Bars are labeled lead when the reference
has >= 4 lead-only notes there (mapped through the beat DTW).

Measures per bar (all over notes starting in the bar):
  high   = share of notes >= C#4 (today's rule, before the 6-bar window)
  off    = share of notes that are off-spot
  offhi  = share of notes that are off-spot AND >= C#4
Prints AUC (0.5 = useless, 1.0 = perfect) for each.
Usage: bar_probe.py SONG.mp3 GUITAR.wav RAW.mid OURS.gp5 REF [skip...]
"""

from __future__ import annotations

import sys
from collections import defaultdict

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import compare_beats as cb  # noqa: E402
import midicvt  # noqa: E402

song, wav, raw_mid, ours_gp5, ref_path, *skip = sys.argv[1:]


def note_features(wav, notes):
    y, sr = sf.read(wav, always_2d=True)
    y = librosa.resample(y.T.astype(np.float32), orig_sr=sr, target_sr=22050)
    sr, hop, nfft = 22050, 256, 4096
    L = np.abs(librosa.stft(y[0], n_fft=nfft, hop_length=hop))
    R = np.abs(librosa.stft(y[1], n_fft=nfft, hop_length=hop))
    S = np.abs(librosa.stft(y[0] - y[1], n_fft=nfft, hop_length=hop))
    M = np.abs(librosa.stft(y[0] + y[1], n_fft=nfft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=nfft)
    out = []
    for n in notes:
        a = int(n.start * sr / hop)
        b = max(a + 2, int(min(n.end, n.start + 0.25) * sr / hop))
        f0 = pretty_midi.note_number_to_hz(n.pitch)
        bins = [int(np.argmin(np.abs(freqs - f0 * k))) for k in (1, 2, 3, 4)]
        l, r = L[bins, a:b].sum(), R[bins, a:b].sum()
        out.append(((l - r) / (l + r + 1e-9), S[bins, a:b].sum() / (M[bins, a:b].sum() + 1e-9)))
    return np.array(out)


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    pos, neg = np.array(pos), np.array(neg)
    return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


notes = [n for i in pretty_midi.PrettyMIDI(raw_mid).instruments for n in i.notes]
f = note_features(wav, notes)
pan, width = f[:, 0], f[:, 1]
pm_, wm = np.median(pan), np.median(width)
ps = 1.4826 * np.median(np.abs(pan - pm_)) + 1e-3
ws = 1.4826 * np.median(np.abs(width - wm)) + 1e-3
dist = np.sqrt(((pan - pm_) / ps) ** 2 + ((width - wm) / ws) ** 2)
_, beats = midicvt.track_beats(song)

# Reference lead bars (in our sheet bars).
ours, _ = cb.read_gp(ours_gp5, [])
ref_all, _ = (cb.read_gpif if ref_path.endswith(".gp") else cb.read_gp)(ref_path, skip)
pc = lambda p: p % 12
allo = cb.by_beat(ours["guitar"] + ours["bass"], pc)
allr = cb.by_beat(ref_all.get("guitar", []) + ref_all.get("bass", []), pc)
pairs = cb.dtw(allo, allr, max(allo) + 1, max(allr) + 1)
roles = cb.guitar_roles(ref_path)
lk = lambda pos, p: (round(pos * 4), p % 12)
lead_only = {lk(*n) for n in roles["lead"]} - {lk(*n) for n in roles["rhythm"]}
lead_per_bar = defaultdict(int)
for s, _pc in lead_only:
    i = pairs.get(s // 4)
    if i is not None:
        lead_per_bar[i // 4 + 1] += 1   # our beat -> our sheet bar (bar 1 = beats 0-3)

from sklearn.mixture import GaussianMixture
X = np.column_stack([pan, width])
pitches = np.array([n.pitch for n in notes])
for k in (2, 3):
    gm = GaussianMixture(k, random_state=0).fit(X)
    lab = gm.predict(X)
    mean_p = [pitches[lab == c].mean() for c in range(k)]
    lead_c = int(np.argmax(mean_p))
    per = defaultdict(lambda: [0, 0, 0])
    for n, c in zip(notes, lab):
        v = per[midicvt.sheet_bar(n.start, beats)]
        v[0] += 1; v[1] += c == lead_c; v[2] += (c == lead_c) and n.pitch >= 61
    lead_bars = {b for b, c in lead_per_bar.items() if c >= 4}
    a1 = auc([v[1] / v[0] for b, v in per.items() if b in lead_bars and v[0] >= 4],
             [v[1] / v[0] for b, v in per.items() if b not in lead_bars and v[0] >= 4])
    a2 = auc([v[2] / v[0] for b, v in per.items() if b in lead_bars and v[0] >= 4],
             [v[2] / v[0] for b, v in per.items() if b not in lead_bars and v[0] >= 4])
    print(f"GMM k={k}: clusters (pan, width, mean pitch, n): " + "; ".join(
        f"{gm.means_[c][0]:+.2f},{gm.means_[c][1]:.2f},{mean_p[c]:.0f},{(lab == c).sum()}" for c in range(k))
        + f" | lead={lead_c}  AUC cluster-share {a1:.2f}  cluster&high {a2:.2f}")
# per-bar median width (low = narrow) and pan
per = defaultdict(list)
for n, pp, ww in zip(notes, pan, width):
    per[midicvt.sheet_bar(n.start, beats)].append((pp, ww))
lead_bars = {b for b, c in lead_per_bar.items() if c >= 4}
mw = lambda v: -np.median([x[1] for x in v])
wmed = np.median(width)
dev = lambda v: abs(np.median([x[1] for x in v]) - wmed)
hi_share = defaultdict(lambda: [0, 0])
for n in notes:
    v = hi_share[midicvt.sheet_bar(n.start, beats)]
    v[0] += 1; v[1] += n.pitch >= 61
okb = [b for b, v in per.items() if len(v) >= 4]
from scipy.stats import rankdata
hs = rankdata([hi_share[b][1] / hi_share[b][0] for b in okb]) / len(okb)
ds = rankdata([dev(per[b]) for b in okb]) / len(okb)
comb = dict(zip(okb, (hs + ds) / 2))
devs = dict(zip(okb, [dev(per[b]) for b in okb]))
print(f"AUC width-deviation bars {auc([devs[b] for b in okb if b in lead_bars], [devs[b] for b in okb if b not in lead_bars]):.2f}  "
      f"high+deviation {auc([comb[b] for b in okb if b in lead_bars], [comb[b] for b in okb if b not in lead_bars]):.2f}")
print(f"AUC narrow bars {auc([mw(v) for b, v in per.items() if b in lead_bars and len(v) >= 4], [mw(v) for b, v in per.items() if b not in lead_bars and len(v) >= 4]):.2f}")
for cut in (1.5, 2.0, 3.0):
    per = defaultdict(lambda: [0, 0, 0, 0])
    for n, d in zip(notes, dist):
        b = midicvt.sheet_bar(n.start, beats)
        v = per[b]
        v[0] += 1
        v[1] += n.pitch >= 61
        v[2] += d > cut
        v[3] += (d > cut) and n.pitch >= 61
    lead_bars = {b for b, c in lead_per_bar.items() if c >= 4}
    res = {}
    for k, name in ((1, "high"), (2, "off"), (3, "offhi")):
        posv = [v[k] / v[0] for b, v in per.items() if b in lead_bars and v[0] >= 4]
        negv = [v[k] / v[0] for b, v in per.items() if b not in lead_bars and v[0] >= 4]
        res[name] = auc(posv, negv)
    print(f"cut {cut}: lead bars {len(lead_bars)}  AUC " + "  ".join(f"{k} {v:.2f}" for k, v in res.items()))
print(f"rhythm spot: pan {pm_:+.2f} width {wm:.2f}; spread pan {ps:.2f} width {ws:.2f}")
print("lead bars:", sorted(b for b, c in lead_per_bar.items() if c >= 4))
