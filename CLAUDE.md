# midiCVT — project conventions

Song in → stems (Demucs) → MIDI per stem (dettato for guitar, Basic Pitch for the
other pitched stems, ADTOF drums) →
beat-grid sheet MIDI → Guitar Pro 5 tab for guitarz (`~/src/python/guitarz`).

## Rights

Non-commercial academic use only. Input songs belong to their bands and rights
holders; midiCVT claims no copyright in the music (see `NOTICE.md`). Every .gp5
carries this in its copyright/notice fields; keep it there.

## Commands

```bash
uv run pytest -q                       # full suite (fast: ML steps are faked)
uv run ruff check .                    # lint; must be clean
uv run python midicvt.py SONG.mp3 --preview              # full run -> out/<song>/
uv run python midicvt.py SONG.mp3 --gps ~/gps   # tab -> ~/gps/<Standard|DropD|D#>
uv run python gp5export.py out/<song>/<song>_sheet.mid out.gp5   # re-export tab only
uv run python split_parts.py out/<song> --song SONG.mp3 [--bars 33-50] [--min-pitch C#4]  # solo -> Lead Guitar
```

## Convention 1: TDD — non-negotiable

- Write the failing test first: red → green → refactor.
- Bugfixes start with a regression test that reproduces the bug.
- Tests never run the real models: fake `split_song`, `transcribe_pitched`,
  `transcribe_drums_adtof`, `track_beats` (see `tests/test_midicvt_cli.py`).

## Convention 2: verbose docstrings — every function

Google style on every module, function and method: one-line summary, a
paragraph of rationale (the *why*), then `Args:` / `Returns:` / `Raises:`.
Test functions get docstrings stating the behavior they pin down.

## Layout

- `midicvt.py` — pipeline + CLI. Outputs `<song>.mid` (real timing),
  `<song>_sheet.mid` (steady tempo, 1/16 grid), `<song>.gp5`, `midi/`, `preview/`.
- `gp5export.py` — sheet MIDI → .gp5: duration splitting, string/fret choice,
  auto tuning (Standard / DropD / D# = all strings half step down, one per song), pyguitarpro writing (same pattern as guitarz `scripts/make_samples.py`).
- Bleed gate (default; `--no-gate` off): `gate_notes` drops notes where the stem is
  >35 dB under its loud parts or below -60 dBFS (Demucs bleed; Basic Pitch finds notes at -80 dB).
- A fresh midicvt run deletes `*.orig.*` split backups (they would restore old notes).
- Timing: `track_beats` = madmom RNN+DBN downbeats (4/4); grid starts at the first
  downbeat (`beats_from_downbeats`). `snap_onsets` (default; `--no-onset-snap` off) moves
  Basic Pitch starts back to the stem's attack (≤0.25 s earlier): BP is 0.1-0.2 s late on
  distorted chords.
- Power-chord fill (default; `--no-chord-fill` off): `chordfill.py` + madmom chord model
  (`midicvt.chord_segments`). Basic Pitch hears only the root/fifth of distorted barre
  chords; strums of only root/fifth (≤ E3, <4 pitches) get root-fifth-octave, root as
  low as the tuning allows. Lead guitar untouched.
- Tuning is decided ONCE in main, from heard notes before chord fill (filled low-D power
  chords made it circular). Drop D needs ≥3% D2 (`LOW_NOTE_SHARE`): reference tabs showed
  1-1.2% false D2 in standard songs (Fly by Night, Hells Bells), 4-8.5% in Drop D songs.
- Fidelity checks vs downloaded tabs: `tools/` (compare_beats.py + probes; research
  scripts, no tests). Reference songs, results and next steps: `tools/FIDELITY.md`.
- Guitar starts are moved `GUITAR_EARLY_SEC` (30 ms) earlier after snap + restrike merge
  (measured ~30 ms late vs reference tabs; tools/FIDELITY.md "Timing").
- guitarz companion (default; `--no-companion` off): `write_companion` writes
  `<song>.sync.json` (`{"version": 1, "tempo", "beats"}`: real time of every sheet beat,
  `beat_times` = inverse of `sheet_beat`) and `<song>.stems/{mix,<stem>}.mp3` (ffmpeg via
  `encode_mp3`, faked in tests; skipped when the MP3 is newer). `--gps`/`--gp5-dir` and
  `split_parts --gps` copy both beside the .gp5; guitarz reads them.
- Lyrics (default; `--no-lyrics` off): `lyrics.py` runs Whisper in another venv
  (`MIDICVT_WHISPER_PYTHON`, default xil-pipeline's venv-whisper) as a subprocess:
  audio decoded by ffmpeg and passed as samples (that venv's PyAV is too new for paths),
  LD_LIBRARY_PATH gets this venv's nvidia/cublas etc. (ctranslate2 needs libcublas.so.12).
  Words -> pyphen syllables -> ONE vocal note per syllable (pitch of the most-overlapping
  Basic Pitch note) -> MIDI lyric events ("weath-", "er-", "man") -> to_grid -> gp5export
  `song_lyrics` (syllables sharing a beat are joined so the in-order text never shifts).
  Weatherman: 188 words, 253 syllables = 253 sung beats. Tests fake `lyrics.transcribe_words`.
  Whisper runs TWICE (VAD on/off) and `merge_words` keeps all VAD words plus raw-pass words
  in VAD gaps (>0.6 s) with p >= 0.5: VAD cut Weatherman bars 106-109, the raw pass lost a verse.
  `--words FILE` = hand-corrected word list instead of Whisper (saved to <song>.words.json).
  A Vocals track WITH lyrics gets rests instead of tied beats (`_add_track(ties=False)`):
  alphaTab (guitarz) gives a syllable to every non-rest beat, ties included (Guitar Pro
  skips ties; TuxGuitar splits syllables only at spaces, so hyphenated words drift there).
- Restrike merge (default; `--no-restrike-merge` off): `merge_restrikes` joins a same-pitch
  note that starts while the note still rings and has no attack in the stem. Runs per stem
  AND after chord fill (a stray fifth inside a held chord becomes a whole chord copy there).
- Chord names: `chordfill.chord_changes` → MIDI text events ("D5", always root+5: madmom's
  maj/min guess flips on power chords) in `<song>.mid`; `to_grid` snaps them; gp5export puts
  them as chord markers + power-chord diagram on Rhythm Guitar (or Guitar) only.
- `split_parts` joins an earlier rhythm/lead split back into one track before re-splitting.
- House convention: every midicvt run auto-finds lead sections (`find_lead_sections`)
  and moves guitar notes C#4+ there to Lead Guitar; `--no-lead-split` turns it off.
- `split_parts.py` — split one stem track into rhythm + lead by sheet bars and pitch;
  rebuilds .mid/_sheet.mid/.gp5; keeps `*.orig.*` backups and always starts from them.
  Bar numbers come from `midicvt.sheet_bar` (same grid as `to_grid`).
- `test_input/`, `out/` — songs and results; never commit songs.

## Gotchas

- TensorFlow's GPU JIT fails on this machine: Basic Pitch uses its ONNX
  model, and ADTOF runs in a subprocess with `CUDA_VISIBLE_DEVICES=-1`.
- dettato (guitar notes) runs on PyTorch CUDA in bf16 and needs torch >= 2.6
  (older torch: "_thnn_fused_gru_cell_cuda not implemented for BFloat16").
  It routes low guitar notes to "synth bass" on a guitar stem: keep every
  pitched track (`midicvt.dettato_notes`), or Drop D is lost.
- ADTOF is installed from git (not on PyPI). It merges crash + ride (49) and
  all toms (47).
- ~/gps holds mostly Guitar Pro 7/8 `.gp` files (zip + Content/score.gpif);
  pyguitarpro cannot read them. guitarz plays them through alphaTab.
