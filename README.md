# midiCVT

Turns a song recording into a Guitar Pro 5 tab for
[guitarz](https://github.com/xilcmd/guitarz):

song → stems (Demucs) → MIDI per stem (dettato for guitar, Basic Pitch for the rest; ADTOF for drums) →
clean-up (bleed gate, note-start fix, repeat join, power chords and chord
names, lead/rhythm split) → beat-grid sheet MIDI (madmom downbeats) →
`.gp5` (string and fret choice, auto tuning: Standard / Drop D / D#).

## Rights

The music is not ours. Songs given to midiCVT belong to their bands and
rights holders; midiCVT claims no copyright in the music it processes, and
its outputs are for **non-commercial academic use only**. No songs, stems or
outputs are ever committed. See [NOTICE.md](NOTICE.md).

## Use

```bash
uv sync                                               # needs ffmpeg; ADTOF comes from git
uv run python midicvt.py "/path/to/song.mp3"          # -> out/<song>/<song>.gp5
uv run python midicvt.py "/path/to/song.mp3" --gps ~/gps   # also copy into guitarz
uv run python split_parts.py out/<song> --song "/path/to/song.mp3" --bars 33-50
uv run python midicvt.py --help                       # every flag
```

Each run also writes a companion for guitarz: `<song>.sync.json` (the real time of
every beat of the tab) and `<song>.stems/` (the song and its stems as MP3). With
`--gps` they are copied beside the tab, and guitarz can play a stem in time with
the tab. `--no-companion` skips them.

Lead Guitar solos are fingered in a home zone: frets 7-15 on the G, B and high E
strings, leaving it only when a note does not fit. `--lead-zone 5-12` moves the
zone; `--lead-zone off` fingers the lead like the rhythm. The same flag works on
`split_parts.py` and `gp5export.py` (rebuild a tab from `out/<song>/<song>_sheet.mid`
without running the song again).

The guitar notes come from [dettato](https://github.com/kobimusic/dettato)
(`--guitar-notes basic-pitch` for the old way). On the
reference tabs it writes more right notes (56% vs 47%) and finds more of the tab's
notes (65% vs 48%); see `tools/FIDELITY.md`. It needs a GPU to be fast (about 30 s
per song on an RTX 3050). Its notes skip the onset snap, restrike merge and early
shift, which made them worse.

Lyrics: Whisper (faster-whisper, in its own venv; default the one xil-pipeline
builds, override with `MIDICVT_WHISPER_PYTHON`) hears the words of the vocal stem.
The Vocals track is rebuilt as one note per sung syllable, so Guitar Pro's lyrics
(which it hands out to notes in order, with no times) land on the right notes, and
the text goes into the tab's lyrics block. Whisper's words are saved as
`<song>.words.json` for checking. `--no-lyrics` keeps the Basic Pitch vocal notes.
The lyrics belong to their writers, like the music.

### Set up Whisper (for lyrics)

Lyrics are optional. With no Whisper venv, a run logs
`vocals: no Whisper venv at ...; lyrics skipped` and still writes the tab and stems.
To get lyrics without xil-pipeline, build a small venv for Whisper next to midiCVT's
own (Whisper needs its own venv: its packages clash with midiCVT's):

```bash
cd /path/to/midiCVT
uv sync                                                  # midiCVT first: its venv lends Whisper the CUDA libraries
uv venv .venv-whisper --python 3.12
uv pip install --python .venv-whisper/bin/python faster-whisper==1.2.1
echo "export MIDICVT_WHISPER_PYTHON=$PWD/.venv-whisper/bin/python" >> ~/.bashrc
source ~/.bashrc
```

- The first run downloads the `large-v3-turbo` model (about 1.6 GB) into
  `~/.cache/huggingface`. Later runs reuse it.
- On an NVIDIA GPU a 3-minute song takes about 20 s. With no GPU it falls back to the
  CPU, which is much slower but works.
- If the GPU fails with `libcublas.so.12` not found, run `uv sync` in midiCVT again:
  the CUDA libraries come from midiCVT's `.venv`.
- To check it: the run log shows `vocals: ... syllables` instead of `lyrics skipped`,
  and the tab gets a Vocals track with words under the notes.
- Whisper mishears some words. Fix them in `out/<song>/<song>.words.json` and run the
  song again with `--words out/<song>/<song>.words.json`.

## Develop

```bash
uv run pytest -q        # fast: every ML step is faked
uv run ruff check midicvt.py gp5export.py chordfill.py split_parts.py tests/
```

Conventions (tests first, Google-style docstrings) are in
[CLAUDE.md](CLAUDE.md). `tools/` holds research scripts that score the
output against downloaded reference tabs; findings are in
[tools/FIDELITY.md](tools/FIDELITY.md).

## License

GPL-3.0; see [LICENSE](LICENSE).
