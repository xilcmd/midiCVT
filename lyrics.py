"""Lyrics: hear the words with Whisper and put them on the tab.

Guitar Pro stores lyrics as plain text, with words split by spaces and
syllables by hyphens ("weath-er-man"), and one track chosen to carry them.
It stores no times: it hands the syllables out, in order, to that track's
notes (rests and tied notes skipped). So the words only line up when the
vocal track has exactly one note per sung syllable.

Basic Pitch's vocal track has far fewer notes than sung syllables
(Weatherman: 184 notes for about 258 syllables), so this module rebuilds
the vocal notes from the lyrics instead: Whisper (faster-whisper, run in
its own venv) gives every word with its start and end; each word is split
into syllables (pyphen); each syllable becomes one note at its time, with
the pitch of the sung note it overlaps most. Sung notes with no words (a
held "ooh") are dropped.

The syllables travel through midicvt's MIDI files as standard MIDI lyric
events, one per syllable, with a trailing hyphen when the word goes on
("weath-", "er-", "man"): the karaoke-file convention. gp5export turns them
into the Guitar Pro lyrics text.

The lyrics belong to their writers, like the music (see NOTICE.md).
"""

from __future__ import annotations

import itertools
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pretty_midi

#: Python of a venv with faster-whisper. Default: the one xil-pipeline
#: builds (``xil setup whisper``); override with MIDICVT_WHISPER_PYTHON.
WHISPER_PYTHON = os.environ.get(
    "MIDICVT_WHISPER_PYTHON",
    str(Path.home() / "src/python/xil-pipeline/venv-whisper/bin/python"))

#: Whisper model; large-v3-turbo runs a 3-minute song in ~7 s on an RTX 3050.
WHISPER_MODEL = "large-v3-turbo"

#: Shortest vocal note, in seconds, so a fast syllable still shows.
MIN_NOTE_SEC = 0.08

#: Smallest gap between two syllable starts. Whisper can give two words the
#: same start; equal starts would make a zero-length vocal note.
MIN_GAP_SEC = 0.01

# Whisper runs in its own process and venv. The audio is decoded by ffmpeg
# here and passed as samples, because that venv's PyAV is newer than its
# faster-whisper expects (file paths fail with "metadata_errors").
_WHISPER_RUNNER = """
import json, subprocess, sys
import numpy as np
from faster_whisper import WhisperModel
wav, model_name, device = sys.argv[1], sys.argv[2], sys.argv[3]
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", wav, "-f", "f32le", "-ac", "1",
                      "-ar", "16000", "-"], capture_output=True, check=True).stdout
audio = np.frombuffer(raw, np.float32)
model = WhisperModel(model_name, device=device,
                     compute_type="float16" if device == "cuda" else "int8")
passes = {}
for name, vad in (("vad", True), ("raw", False)):
    segments, _ = model.transcribe(audio, language="en", word_timestamps=True,
                                   vad_filter=vad, beam_size=5)
    passes[name] = [{"start": w.start, "end": w.end, "word": w.word.strip(),
                     "p": w.probability} for s in segments for w in s.words]
json.dump(passes, sys.stdout)
"""

#: A gap word from the unfiltered pass needs this confidence to be added.
GAP_MIN_P = 0.5
#: The filtered pass "heard something here" within this many seconds.
GAP_SEC = 0.6
#: A word with no other word this close on either side is a Whisper
#: invention ("you." alone in a quiet intro, then 25-40 s of nothing).
LONE_SEC = 8.0


@dataclass
class Syllable:
    """One sung syllable.

    Attributes:
        start: when it is sung, in seconds.
        end: when it ends, in seconds.
        text: the letters, e.g. "weath".
        word_end: True for the last syllable of a word.
    """

    start: float
    end: float
    text: str
    word_end: bool


def _cuda_lib_path() -> str:
    """Return a library path that holds CUDA 12 cuBLAS and cuDNN.

    The Whisper venv's ctranslate2 needs libcublas.so.12, which that venv
    does not ship; midiCVT's own venv has it (installed with PyTorch).

    Returns:
        A value for LD_LIBRARY_PATH (the current one kept at the end).
    """
    import site

    dirs = []
    for sp in site.getsitepackages():
        for lib in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
            d = Path(sp) / "nvidia" / lib / "lib"
            if d.is_dir():
                dirs.append(str(d))
    old = os.environ.get("LD_LIBRARY_PATH", "")
    return ":".join(dirs + ([old] if old else []))


def transcribe_words(wav: Path, python: str = WHISPER_PYTHON,
                     model: str = WHISPER_MODEL) -> list[dict] | None:
    """Hear the words of a vocal stem with Whisper.

    Runs faster-whisper in its own venv (see :data:`WHISPER_PYTHON`), on
    the GPU when one is free, else on the CPU, twice: with its speech
    filter (VAD) and without, then merges the two (:func:`merge_words`).
    Each pass misses words the other hears: on Weatherman the filter cut
    "I wanna be a weatherman" (bars 106-109), while the unfiltered pass
    lost a whole verse.

    Args:
        wav: the vocal stem.
        python: the Whisper venv's python.
        model: the Whisper model name.

    Returns:
        Words as dicts with start, end (seconds), word and p (confidence),
        in time order; None when no Whisper venv is found.

    Raises:
        subprocess.CalledProcessError: if Whisper fails on both devices.
    """
    if not Path(python).is_file():
        return None
    env = dict(os.environ, LD_LIBRARY_PATH=_cuda_lib_path())
    for device in ("cuda", "cpu"):
        run = subprocess.run([python, "-c", _WHISPER_RUNNER, str(wav), model, device], check=False,
                             capture_output=True, text=True, env=env)
        if run.returncode == 0:
            passes = json.loads(run.stdout)
            return merge_words(passes["vad"], passes["raw"])
        if device == "cpu":
            raise subprocess.CalledProcessError(run.returncode, python, run.stdout, run.stderr)
    return None


def merge_words(vad: list[dict], raw: list[dict], gap: float = GAP_SEC,
                min_p: float = GAP_MIN_P) -> list[dict]:
    """Merge Whisper's filtered and unfiltered passes into one word list.

    Every word of the filtered pass is kept. A word of the unfiltered pass
    is added only where the filtered pass heard nothing within ``gap``
    seconds, and only when Whisper is at least ``min_p`` sure of it (unsure
    words in near silence are guesses). A word that repeats the previous
    one within 0.1 s is dropped, and so is a lone word with no other word
    within :data:`LONE_SEC` on either side (Whisper invents "you." in quiet
    intros: 4 of 22 songs).

    Args:
        vad: words of the pass with the speech filter on.
        raw: words of the pass with it off.
        gap: how near a filtered word must be to count as "heard here".
        min_p: lowest confidence for an added word.

    Returns:
        The merged words, in time order.
    """
    starts = [w["start"] for w in vad]
    added = [w for w in raw if w.get("p", 1.0) >= min_p
             and all(abs(w["start"] - t) > gap for t in starts)]
    out: list[dict] = []
    for w in sorted(vad + added, key=lambda w: w["start"]):
        if out and abs(w["start"] - out[-1]["start"]) <= 0.1 and \
                w["word"].strip(".,!?").lower() == out[-1]["word"].strip(".,!?").lower():
            continue
        out.append(w)
    # Drop lone words (see LONE_SEC): real lyrics come in lines.
    return [w for i, w in enumerate(out)
            if any(abs(w["start"] - o["start"]) <= LONE_SEC
                   for j, o in enumerate(out) if j != i)]


def syllables(word: str) -> list[str]:
    """Split a word into its sung syllables.

    Uses pyphen's US English hyphenation dictionary ("weath-er-man").
    Punctuation is dropped; letter case is kept.

    Args:
        word: a word as Whisper wrote it, e.g. "weatherman,".

    Returns:
        The syllables; empty when the word has no letters.
    """
    import pyphen

    clean = re.sub(r"[^A-Za-z']", "", word).strip("'")
    if not clean:
        return []
    return pyphen.Pyphen(lang="en_US").inserted(clean).split("-")


def syllable_times(words: list[dict]) -> list[Syllable]:
    """Give every syllable of every word its own time.

    Whisper times whole words; a word's syllables share its time span
    evenly, which is close enough for one note each.  Starts are kept at least
    :data:`MIN_GAP_SEC` apart, because Whisper can give two words the same
    start.

    Args:
        words: Whisper words (start, end, word), in time order.

    Returns:
        The syllables in time order.
    """
    out: list[Syllable] = []
    for w in words:
        parts = syllables(w["word"])
        if not parts:
            continue
        step = max(w["end"] - w["start"], MIN_NOTE_SEC) / len(parts)
        for k, text in enumerate(parts):
            a = w["start"] + k * step
            out.append(Syllable(a, a + step, text, k == len(parts) - 1))
    # Keep starts strictly increasing (see MIN_GAP_SEC). Syllables this close
    # snap to the same sixteenth and are written as one (gp5export).
    out.sort(key=lambda s: s.start)
    for prev, s in itertools.pairwise(out):
        if s.start < prev.start + MIN_GAP_SEC:
            s.start = prev.start + MIN_GAP_SEC
            s.end = max(s.end, s.start + MIN_GAP_SEC)
    return out


def vocal_notes(sylls: list[Syllable], sung: list[pretty_midi.Note],
                velocity: int = 80) -> list[pretty_midi.Note]:
    """Make one vocal note per syllable, at the pitch the singer sang.

    The pitch is that of the sung note (from Basic Pitch) that overlaps
    the syllable most; with no overlap, the nearest sung note's. A note
    ends at its syllable's end but never after the next syllable starts.

    Args:
        sylls: syllables in time order.
        sung: Basic Pitch's vocal notes.
        velocity: MIDI velocity for the notes.

    Returns:
        One note per syllable (empty if there are no sung notes).
    """
    if not sung:
        return []
    notes = []
    for i, s in enumerate(sylls):
        over = [(min(s.end, n.end) - max(s.start, n.start), n) for n in sung]
        best = max(over, key=lambda x: x[0])
        if best[0] <= 0:
            best = min(((abs(n.start - s.start), n) for n in sung), key=lambda x: x[0])
        end = s.end
        if i + 1 < len(sylls):
            end = min(end, sylls[i + 1].start)
        end = max(end, s.start + MIN_NOTE_SEC)
        if i + 1 < len(sylls):
            end = min(end, sylls[i + 1].start)
        notes.append(pretty_midi.Note(velocity, best[1].pitch, s.start, end))
    return notes


def midi_lyrics(sylls: list[Syllable]) -> list[pretty_midi.Lyric]:
    """Turn syllables into MIDI lyric events, one per syllable.

    A syllable that is not the end of its word gets a trailing hyphen, the
    karaoke-file convention ("weath-", "er-", "man").

    Args:
        sylls: syllables in time order.

    Returns:
        pretty_midi lyric events.
    """
    return [pretty_midi.Lyric(s.text + ("" if s.word_end else "-"), s.start) for s in sylls]


def beat_text(parts: list[str]) -> str:
    """Write the syllables that share one beat as one syllable.

    Two syllables can snap onto the same sixteenth. Guitar Pro would give
    the second one to the next note and shift every later word, so they
    are written together; the joined text keeps the last one's hyphen.

    Args:
        parts: MIDI lyric texts on one beat, in order.

    Returns:
        One syllable text, e.g. "weather-".
    """
    return "".join(p.rstrip("-") for p in parts[:-1]) + parts[-1]


def lyric_text(parts: list[str]) -> str:
    """Join MIDI lyric texts into Guitar Pro's lyrics text.

    A hyphen-ended syllable is followed directly by the next one; any other
    ends a word, followed by a space.

    Args:
        parts: one text per beat, in order, e.g. ["weath-", "er-", "man"].

    Returns:
        Text such as "weath-er-man best".
    """
    out = ""
    for p in parts:
        out += p if p.endswith("-") else p + " "
    return out.rstrip()
