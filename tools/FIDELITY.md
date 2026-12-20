# Fidelity checks against downloaded tabs

Scratch-quality research tools (no tests; not part of the pipeline). Run them
from the project root with the project venv.

## Tools

| Script | What it does |
|---|---|
| `compare_beats.py OURS.gp5 REF [skip...]` | Note scores (found / right) per part, drums by kind, lead-sorting score. Beat-level DTW alignment, so 2/4 bars and pickups are fine. Reads GP3-5 and GP7/8 `.gp` (zip + `Content/score.gpif`, shared ids, ties, tuplets, extra drum keys 91-98). `REF_SCALE=2` when the reference is written half time. Skip args: a word skips any track name holding it; `=Name` skips exactly that track. Tracks named after players are classed by string count. |
| `width_probe.py SONG GUITAR.wav GUITAR.mid BARS` | Stereo width of notes in given solo bars vs other bars. |
| `pan_probe.py SONG GUITAR.wav RAW.mid OURS.gp5 REF LEADWORDS SCALE` | Pan/width of our notes matched to the reference's lead vs rhythm tracks. |
| `bar_probe.py SONG GUITAR.wav RAW.mid OURS.gp5 REF [skip...]` | AUC of per-bar measures (today's C#4 share, off-spot, GMM clusters, narrow bars) for spotting the reference's lead bars. |

"RAW.mid" = guitar transcribed without chord fill or lead split:
`midicvt.py SONG --stems-dir out/<song>/stems/htdemucs_6s --out out/_raw/<song> --only guitar bass --no-chord-fill --no-lead-split`

## Reference songs (tab | recording)

| Song | Tab | Recording | Tuning |
|---|---|---|---|
| Fly by Night | `~/gps/rush/fly_by_night.gp3` | `/mnt/g/iTunes/Music/Rush/Fly By Night/05 Fly by Night.mp3` | Standard |
| Hells Bells | `~/gps/Standard/AC_DC-Hells Bells-07-10-2026.gp` (skip `Vocals`) | `/mnt/g/iTunes/Music/AC_DC/Back In Black/01 Hells Bells.mp3` | Standard |
| Higher | `~/gps/DropD/Creed-Higher-07-06-2026.gp` (skip `Vocals`, `REF_SCALE=2`) | `/mnt/g/iTunes/Music/Creed/Human Clay/Higher.mp3` | Drop D |

Higher: tab is 348 s at its written 78 BPM, the mp3 is 283 s (different
version?), 3 unnamed guitar tracks (6192 notes); its "found" scores are not
meaningful and it has no lead track for lead sorting.

## Results (2026-11-30, after the tuning fix)

| Part | Fly by Night found / right | Hells Bells found / right | Higher right |
|---|---|---|---|
| Guitar, exact note | 66% / 47% | 44% / 43% | 57% |
| Guitar, note name | 72% / 51% | 58% / 56% | 69% |
| Bass, exact note | 70% / 71% | 89% / 81% | 54% |
| Drums, by kind | 62% / 60% | 81% / 86% | 78% |

Drums: kick/hi-hat strong; cymbals weak (ADTOF finds almost no ride; 27-35%).
Bar lines: Fly by Night 111/112 bars match at a fixed 1-bar shift (our empty bar 1).

Lead sorting baseline (reference lead-only notes we found that sit in our Lead
track / reference rhythm-only notes wrongly in our Lead track):
Fly by Night 0% / 7%; Hells Bells 29% / 21%.

## Tuning (fixed 2026-11-30)

Raw guitar D2 share (before chord fill): Fly by Night 1.0%, Hells Bells 1.2%
(Standard); Higher 4.9% (Drop D); Max Q 03/06/07/09/12: 4.1-8.5%. Rule now
>= 3% (`gp5export.LOW_NOTE_SHARE`), decided once before chord fill. "Low D only
counts without a bass D at the same time" was tested and rejected: 38-76% in
both tunings.

## Ideas from another chat's script (2026-11-30)

- Chord (polyphony) check for lead bars: FAILS alone. Fly by Night solo bars
  have 3+ notes sounding 58% of the time vs 60% elsewhere (rhythm plays under
  the solo in the same stem).
- Mid/Side ("lead is centered"): depends on the mix.
  - Fly by Night: lead centered and narrow (width 0.26 vs 0.50). Per-bar
    "narrower than usual" AUC 0.97 (today's C#4 rule: 0.48).
  - Hells Bells: lead partly hard right (Angus's side), width same as rhythm.
    "Narrow" AUC 0.50; today's rule 0.67; GMM stereo clusters 0.63.
  - Till We Say Goodbye: everything centered; no stereo information.
- Stricter Basic Pitch settings (onset 0.55, frame 0.35, min 45 ms, velocity
  >= 24): NOT tested yet. Our guitar "right" is only 43-57%.

## Next

1. User is collecting more tab + recording pairs (format: `tab | mp3`). Wanted:
   same version as the recording, lead and rhythm in separate tracks, varied
   bands/tunings, clear solos.
2. With 6-10 songs: run all checks per song, find which stereo patterns are
   common, then build an adaptive stereo hint for lead detection (use it only
   when the song shows a clear pattern), measured with the lead-sorting score.
3. Then test stricter note settings against the same set.

## Round 2: 9 reference songs (2026-12-01)

Added: Freewill, Limelight, Red Sector 'A' (Rush); The Ocean, The Wanton Song
(Led Zeppelin); La Grange (ZZ Top). Per-song settings (skip words, LEAD,
LEAD_WHILE, REF_SCALE) are in `tools/run_refs.sh`; full output
`out/refs_report.txt`. comparer now unfolds GP3-5 repeats/endings.
The Ocean is NOT scorable: 4/4 + 7/8 riff, beat DTW drifts by half beats
(1% of guitar notes align).

Tuning: all 6 new songs Standard, auto got all 6 right (raw D2 0.0-0.6%).

Note scores, guitar exact (found / right): Fly by Night 66/47, Hells Bells
44/42, Freewill 40/36, Limelight 51/44, Red Sector A 32/28, Wanton 36/41,
La Grange 57/61. Bass right 42-81%. Drums by kind found 32-86% (La Grange
hi-hat 9%; Limelight we write 2.3x too many drum hits).

Lead sorting (ref lead-only notes in our Lead track): Fly by Night 0%,
Hells Bells 34%, Freewill 87% (15 notes), Limelight 0%, Wanton 0%,
La Grange 0%. Today's lead finder is weak.

Per-bar AUC for spotting the reference's lead bars:

| Song | high share (today) | narrow | width deviation | high + deviation |
|---|---|---|---|---|
| Fly by Night | 0.48 | 0.97 | 0.80 | 0.74 |
| Hells Bells | 0.76 | 0.61 | 0.65 | 0.78 |
| Freewill | 0.91 | 0.93 | 0.82 | 0.95 |
| Limelight | 0.97 | 0.23 | 0.54 | 0.81 |
| Wanton Song | 0.31 | 0.45 | 0.35 | 0.25 |
| La Grange | 0.61 | 0.70 | 0.39 | 0.51 |
| mean | 0.67 | 0.65 | 0.59 | 0.67 |

Conclusions: stereo direction differs per song (solo narrower in Fly by
Night/Freewill, wider in Limelight); no stereo measure beats today's
high-note share on average. BUT the per-bar high share is often strong
(Limelight 0.97, Freewill 0.91) while the sections built from it miss the
solo, so the section step (6-bar window, 45% threshold, 4-bar minimum, which
notes move) loses signal. Best next lead work: tune/redo the section step
against the lead-sorting score, not stereo.

## Lead section step tuned (2026-12-01)

`tools/lead_eval.py`: scores a splitter on raw guitar notes vs the 6
reference songs with lead tracks (R = true-lead notes called lead, F = true-
rhythm notes called lead, J = R - F). Cached beats/roles in
out/_raw/<song>/lead_eval.pkl. Also checked against the user's confirmed
solos in Till We Say Goodbye (33-50, 72-84, 105-114).

| Settings | mean J | Till We Say Goodbye false lead |
|---|---|---|
| old: C#4, window 6, 45%, min 4 bars, pad 1 | +0.31 | 0% |
| NEW default: C#4, window 2, 40%, min 3 bars, pad 1 | +0.40 | 3% |
| B3 (59), window 2, 40%, min 4, pad 0 | +0.42 | 3% |
| best unconstrained (B3, w2, 40%, min 2) | +0.45 (leave-one-out +0.40) | too many sections |

Kept the user's C#4 convention (B3 gain +0.02 = noise). New per song J:
Fly by Night +0.29 (was -0.05), Hells Bells +0.15, Freewill +0.58,
Limelight +0.86, Wanton +0.12 (was 0), La Grange +0.37.
Tried and rejected: moving single (non-chord) notes below the lead pitch
inside sections (+0.01).
Still weak: Hells Bells (Angus doubles riffs; solo partly below C#4) and
Wanton Song (lead = 1-bar fills).

## Basic Pitch guitar settings (2026-12-01)

`tools/notes_eval.py`: caches Basic Pitch model output per song, re-runs
note creation + copies of gate/snap/merge per trial, scores right (precision)
and found (recall) vs 7 reference tabs (not The Ocean, not Higher).
Baseline (onset 0.55, frame 0.30, 70 ms): right 47%, found 48%, F1 0.478.

- Onset/frame grid (0.4-0.8 x 0.2-0.5): today's values ARE the F1 maximum;
  stricter only trades found for right (onset 0.70: right 54%, found 38%).
- Minimum length 45-170 ms: 70 ms best F1. Velocity filter >= 24 (other
  chat's idea): no effect at all (no notes that quiet after the gate);
  >= 55 only trades found for right. Melodia off: worse (F1 0.464).
- Gate / onset snap / restrike merge: no effect on the score either way
  (they are for readable tabs).
- CONCLUSION: no settings change; the other chat's stricter settings give
  nothing.

Kinds of our guitar notes (all 7 songs):
right 51%; right pitch but 2-4 sixteenths off 17%; octave error 12%;
octave + timing 5%; other wrong pitch 7%; extra note where the tab is
silent 4% (Red Sector A 14%: synth leaking into the guitar stem?);
overtone (5th above) 3% (Wanton Song 12%); 1-2 semitones 1%.
Next targets: timing 2-4 steps off (grid? tab simplification?), then
octave errors.

## Timing (2026-12-01)

Of our guitar notes with the right pitch but 2-4 sixteenths off, 68% are
LATE (35% exactly 2 late). 75% of those late ones are "copies": the same
pitch also starts at the tab's position. Own-pitch loudness rise
(tools/restrike_probe.py, CQT, 3 harmonics) does NOT separate them from real
repeats (median rise 4.2 dB vs 5.3 dB; any cut joins about as many real
repeats), so they are most likely real re-picks the tab writers wrote as one
held note — not our error. Only 23% of the late ones lack a found start.

Steady lag: matched notes (within 1/16) were a median +0.28 sixteenth
(15-60 ms) late; 33% one late vs 13% one early. Moving guitar starts 30 ms
earlier (after snap + restrike merge) puts 60.8% on the exact sixteenth (was
54.6%); per song best 20-50 ms. SHIPPED: midicvt.GUITAR_EARLY_SEC = 0.03,
shift_starts(), guitar only (bass not measured), off with --no-onset-snap.

## Octave errors (2026-12-01): no fix shipped

Of octave-off guitar notes: 68% are EXTRA (we also have the right note;
41% copy an octave up, 29% down), ~30% are in the wrong octave instead.
Tried (tools/notes_eval.py, 7 songs, with the 30 ms shift):
- drop the upper / lower / quieter note of a simultaneous octave pair at
  velocity ratios 0.5-99: best F1 0.4763 vs 0.4760 (noise); stronger rules
  lose more real notes than wrong ones (tabs contain real chord octaves).
- move a lone note an octave toward the median of its neighbours (0.5-2 s,
  7-12 semitones): always worse (F1 0.457-0.476).
Conclusion: octave errors are ambiguous for simple rules; leave them.

## Lead fingering zone (2026-12-19)

User: solos sat at frets 15-19 on the A and D strings; they play solos at
frets 7-15 on G/B/e. Cause: `fret_chord` is greedy (stays near the last note)
with no string or zone preference, so a run that climbs on the D string stays
there. Fix: `_zone_cost` for the Lead Guitar track only (2.0 per fret outside
7-15, 4.0 per string below G), `--lead-zone LOW-HIGH|off`.

tools/position_eval.py re-frets the reference tabs' own lead notes (pitches
from the tab, so fingering only) and compares strings with the player's:

| Song | notes | same string off -> on | players in zone |
|---|---|---|---|
| Fly by Night | 128 | 37.5% -> 87.5% | 77% |
| Hells Bells | 1299 | 58.9% -> 46.0% | 20% (Angus plays low) |
| Limelight | 71 | 69.0% -> 84.5% | 47% |
| The Ocean | 516 | 42.6% -> 61.4% | 56% |
| The Wanton Song | 111 | 23.4% -> 24.3% | 19% |
| La Grange | 439 | 27.1% -> 89.1% | 58% |
| TOTAL | 2564 | 47.9% -> 58.7% | 37% |

Weights tried: fret cost 0.25-2, string cost 0.5-4, zones 7-15 / 5-15 / 5-17;
2.0/4.0/7-15 has the best song average and the most notes in the zone
(note-weighted best was 1.0/4.0 at 62.1%, but 51% on La Grange). User's songs,
lead notes in the zone off -> on: Weatherman 31% -> 83%, Till We Say Goodbye
33% -> 80%, Silent Night 18% -> 79%; high on A/D/E (fret 12+) 52% -> 4% on
Silent Night. Phrase-wide (non-greedy) search was not needed.

## dettato as the guitar note finder (2026-12-19)

[dettato](https://github.com/kobimusic/dettato) 2.0.1 (Apache-2.0, multi-
instrument, about 3 weeks old) on the same Demucs guitar stems, scored with
`tools/notes_eval.py`'s `score()` on the 7 aligned reference songs
(right / found):

| Song | Basic Pitch (today) | dettato |
|---|---|---|
| Fly by Night | 49% / 68% | 52% / 87% |
| Hells Bells | 47% / 45% | 55% / 52% |
| Freewill | 43% / 44% | 46% / 66% |
| Limelight | 45% / 51% | 56% / 75% |
| Red Sector A | 34% / 38% | 50% / 44% |
| The Wanton Song | 49% / 40% | 61% / 55% |
| La Grange | 63% / 51% | 76% / 77% |
| mean | 47.2% / 48.0% (F1 0.476) | 56.4% / 65.3% (F1 0.605) |

- Track choice: on a guitar stem dettato spreads guitar notes over
  "electric guitar", "piano", "sax", "synth bass" tracks. Guitar-program
  tracks only: 53.5% / 50.1% (Fly by Night mostly went to "electric piano").
  All pitched tracks (drums out) is best; leaving bass programs out scores
  the same but loses Drop D low Ds (Weatherman: 275 D2 in "synth bass", 10 in
  "electric guitar"; auto tuning then said Standard).
- Clean-up steps on dettato notes (gate / snap / merge / 30 ms shift): gate
  no effect; snap -0.5 point; merge right +2 but found -7 (F1 0.585);
  shift -0.1. Shipped: gate only.
- Out-of-key filter (Basic Pitch notes, Krumhansl-style best scale): only ~5%
  of notes are out of key; best F1 0.4797 vs 0.4760. Not shipped.
- Needs torch >= 2.6 (bf16 GRU on CUDA); torch went 2.2.2 -> 2.16 on Linux
  (Intel Mac keeps demucs' <2.3 pin). Demucs checked after the upgrade.
- Shipped as `--guitar-notes dettato`, the default after the user's
  listening check on Weatherman ("much higher quality -- definitely
  better"). `--guitar-notes basic-pitch` keeps the old way.

### Tuning with dettato (2026-12-20)

The first full rebuild with dettato notes moved 6 of 24 songs to another
tuning folder (Till We Say Goodbye Standard -> D#; Mercury in Retrograde,
Heavy, The Longer Now Standard -> Drop D; The Sound of Silence, Max Q
Drop D -> Standard). The 3% low-note rule was measured on Basic Pitch notes
(it got all 9 reference songs right), and dettato hears low notes
differently. Fix: with dettato on the guitar, Basic Pitch still transcribes
the guitar (about 20 s) only to decide the tuning; the tab keeps dettato's
notes.
