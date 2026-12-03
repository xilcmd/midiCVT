"""Probe: are solo notes centered (mid) and rhythm notes wide (side)?

For each guitar note, measure the stereo width at the note's own
frequencies (fundamental + 3 harmonics) during its first 0.25 s:
width = |L - R| / (|L| + |R|) summed over those STFT bins. 0 = dead center
(same in both speakers), ~1 = only one side or out of phase.
Compares notes in known solo bars vs other bars, split by register.
"""

from __future__ import annotations

import sys

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

import midicvt

song, wav, mid, bars_arg = sys.argv[1:5]
solo = set()
for part in bars_arg.split(","):
    a, b = map(int, part.split("-"))
    solo.update(range(a, b + 1))

y, sr = sf.read(wav, always_2d=True)
y = y.T.astype(np.float32)
y = librosa.resample(y, orig_sr=sr, target_sr=22050)
sr = 22050
hop, nfft = 256, 4096
L = np.abs(librosa.stft(y[0], n_fft=nfft, hop_length=hop))
R = np.abs(librosa.stft(y[1], n_fft=nfft, hop_length=hop))
Sd = np.abs(librosa.stft(y[0] - y[1], n_fft=nfft, hop_length=hop))
Sm = np.abs(librosa.stft(y[0] + y[1], n_fft=nfft, hop_length=hop))
freqs = librosa.fft_frequencies(sr=sr, n_fft=nfft)

_, beats = midicvt.track_beats(song)
pm = pretty_midi.PrettyMIDI(mid)
rows = []
for inst in pm.instruments:
    if "guitar" not in inst.name:
        continue
    for n in inst.notes:
        a = int(n.start * sr / hop)
        b = max(a + 2, int(min(n.end, n.start + 0.25) * sr / hop))
        f0 = pretty_midi.note_number_to_hz(n.pitch)
        bins = [int(np.argmin(np.abs(freqs - f0 * k))) for k in (1, 2, 3, 4)]
        side = Sd[bins, a:b].sum()
        midv = Sm[bins, a:b].sum()
        bal = abs(L[bins, a:b].sum() - R[bins, a:b].sum()) / (L[bins, a:b].sum() + R[bins, a:b].sum() + 1e-9)
        rows.append((midicvt.sheet_bar(n.start, beats), n.pitch, side / (midv + 1e-9), bal))

def report(label, sel):
    if not sel:
        print(f"  {label:34} (none)")
        return
    s = np.array([r[2] for r in sel]); b = np.array([r[3] for r in sel])
    print(f"  {label:34} n={len(sel):5}  side/mid median {np.median(s):.2f}  "
          f"share centered(<0.3) {np.mean(s < 0.3):.0%}  L/R imbalance median {np.median(b):.2f}")

print(song.split("/")[-1])
hi = lambda r: r[1] >= 61
report("solo bars, notes C#4+", [r for r in rows if r[0] in solo and hi(r)])
report("solo bars, notes below C#4", [r for r in rows if r[0] in solo and not hi(r)])
report("other bars, notes C#4+", [r for r in rows if r[0] not in solo and hi(r)])
report("other bars, notes below C#4", [r for r in rows if r[0] not in solo and not hi(r)])
