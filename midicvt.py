"""midicvt - song in, MIDI out.

Steps:
  1. Split the song into stems with Demucs (htdemucs_6s: vocals, bass,
     drums, piano, guitar, other). Skip with --stems-dir if you already
     have stems.
  2. Turn each pitched stem into MIDI with Basic Pitch, using settings
     tuned per instrument.
  3. Turn the drum stem into MIDI with a band-split onset finder
     (kick / snare / hi-hat).
  4. Write one .mid per stem plus one combined multi-track .mid.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
logging.getLogger().setLevel(logging.ERROR)

import librosa
import numpy as np
import pretty_midi

STEM_NAMES = ("vocals", "bass", "drums", "piano", "guitar", "other")
SR = 44100


@dataclass(frozen=True)
class PitchedSettings:
    program: int  # General MIDI program number (0-based)
    min_hz: float | None
    max_hz: float | None
    onset_threshold: float = 0.5
    frame_threshold: float = 0.3
    min_note_ms: float = 80.0
    melodia_trick: bool = True
    mono: bool = False  # keep only the strongest note at a time


PITCHED: dict[str, PitchedSettings] = {
    # Bass: low range only, one note at a time.
    "bass": PitchedSettings(program=33, min_hz=30, max_hz=400,
                            onset_threshold=0.5, frame_threshold=0.3,
                            min_note_ms=90, mono=True),
    # Vocals: a single melody line.
    "vocals": PitchedSettings(program=53, min_hz=70, max_hz=1200,
                              onset_threshold=0.6, frame_threshold=0.35,
                              min_note_ms=100, mono=True),
    "piano": PitchedSettings(program=0, min_hz=27, max_hz=4200,
                             onset_threshold=0.5, frame_threshold=0.3,
                             min_note_ms=60),
    "guitar": PitchedSettings(program=29, min_hz=75, max_hz=1400,
                              onset_threshold=0.55, frame_threshold=0.3,
                              min_note_ms=70),
    "other": PitchedSettings(program=48, min_hz=40, max_hz=4000,
                             onset_threshold=0.6, frame_threshold=0.35,
                             min_note_ms=100),
}

# General MIDI drum notes.
KICK, SNARE, HIHAT = 36, 38, 42
TOM, CYMBAL = 47, 49
ADTOF_KICK = 35  # ADTOF writes kick as 35 (Acoustic Bass Drum)

# ADTOF runs in its own process on the CPU: TensorFlow's GPU JIT fails on
# this machine, and hiding the GPU must not affect Demucs (PyTorch).
_ADTOF_RUNNER = """
import sys
from adtof.model.model import Model
model, hp = Model.modelFactory(modelName="Frame_RNN", scenario="adtofAll", fold=0)
model.predictFolder(sys.argv[1], sys.argv[2], **hp)
"""


def log(msg: str) -> None:
    print(f"[midicvt] {msg}", flush=True)


# --------------------------------------------------------------------- split

def split_song(song: Path, work: Path, model: str) -> dict[str, Path]:
    out = work / "stems"
    stem_dir = out / model
    if len(list(stem_dir.glob("*.wav"))) >= 4:
        log(f"reusing stems in {stem_dir}")
        return {p.stem: p for p in stem_dir.glob("*.wav")}
    log(f"splitting with Demucs ({model}) ...")
    subprocess.run(
        [sys.executable, "-m", "demucs", "-n", model, "-o", str(out),
         "--filename", "{stem}.{ext}", str(song)],
        check=True,
    )
    stem_dir = out / model
    stems = {p.stem: p for p in stem_dir.glob("*.wav")}
    log(f"stems: {', '.join(sorted(stems))}")
    return stems


def find_stems(stem_dir: Path, work: Path) -> dict[str, Path]:
    """Map files like 'Song_bass.m4a' to stem names; convert to wav."""
    conv = work / "stems_wav"
    conv.mkdir(parents=True, exist_ok=True)
    stems: dict[str, Path] = {}
    for p in sorted(stem_dir.iterdir()):
        if not p.is_file():
            continue
        name = p.stem.lower()
        for stem in STEM_NAMES:
            if name.endswith(stem):
                wav = conv / f"{stem}.wav"
                if not wav.exists():
                    subprocess.run(
                        ["ffmpeg", "-v", "error", "-y", "-i", str(p),
                         "-ar", str(SR), str(wav)], check=True)
                stems[stem] = wav
    log(f"stems found: {', '.join(sorted(stems)) or 'none'}")
    return stems


def is_silent(path: Path, threshold_db: float = -45.0) -> bool:
    y, _ = librosa.load(path, sr=22050, mono=True)
    if y.size == 0:
        return True
    rms = librosa.feature.rms(y=y)[0]
    loud = np.percentile(rms, 95)
    return 20 * np.log10(loud + 1e-10) < threshold_db


# --------------------------------------------------------------- bleed gate

#: A note is bleed when the stem under it is this many dB below the stem's
#: loud parts (its 95th-percentile level). Measured on the Max Q album:
#: real notes sit 0-20 dB under, bleed 50-70 dB under.
GATE_REL_DB = 35
#: A note is bleed when the stem under it never reaches this level (dBFS),
#: whatever the stem's own level. This catches stems that are bleed from
#: start to end (the piano stem of a song with no piano peaks near -35 dB
#: and its notes play at -75 to -85 dB).
GATE_FLOOR_DB = -60


def gate_notes(inst: pretty_midi.Instrument, wav: Path,
               rel_db: float = GATE_REL_DB,
               floor_db: float = GATE_FLOOR_DB) -> int:
    """Drop notes where the stem is really silent (Demucs bleed).

    Demucs leaves faint traces of the other instruments in every stem, and
    Basic Pitch (and ADTOF) find note shapes in them far below hearing, so a
    song's quiet intro can sprout bass and piano notes. For each note, the
    loudest moment of the stem during the note's first 0.3 s (its attack;
    long notes fade) is compared with two limits: ``rel_db`` under the
    stem's loud parts, and the absolute ``floor_db``. A note below either
    is dropped. The track is changed in place.

    Args:
        inst: the transcribed track; its notes are filtered in place.
        wav: the stem audio the track was transcribed from.
        rel_db: how far under the stem's loud parts (95th percentile of
            ~23 ms frames) a note may be, in dB.
        floor_db: lowest level a note may have, in dBFS.

    Returns:
        How many notes were dropped.
    """
    y, sr = librosa.load(wav, sr=22050, mono=True)
    hop = 512
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    db = 20 * np.log10(rms + 1e-9)
    limit = max(float(np.percentile(db, 95)) - rel_db, floor_db)

    kept = []
    for n in inst.notes:
        a = int(n.start * sr / hop)
        b = max(a + 2, int(min(n.end, n.start + 0.3) * sr / hop))
        level = float(db[a:b].max()) if a < len(db) else -200.0
        if level >= limit:
            kept.append(n)
    dropped = len(inst.notes) - len(kept)
    inst.notes = kept
    return dropped


# ------------------------------------------------------------- note starts

def snap_onsets(inst: pretty_midi.Instrument, wav: Path,
                max_early: float = 0.25, max_late: float = 0.03) -> int:
    """Move late note starts back to the real attack in the stem, in place.

    Basic Pitch marks distorted chords 0.1-0.2 s after their attack (on
    Weatherman: 0.66 s for an attack at 0.46 s), which is one or two
    sixteenths late on the sheet. librosa's onset detector (backtracked
    to where the attack begins) finds the attack itself. A note moves to
    the latest attack from ``max_early`` before to ``max_late`` after its
    start; with none in that window it stays, so a note is never pulled
    onto an earlier note's attack. Note ends do not move.

    Args:
        inst: a pitched track (real timing); changed in place.
        wav: the stem it was transcribed from.
        max_early: how far back an attack may be, in seconds.
        max_late: how far after the start an attack may be, in seconds.

    Returns:
        How many notes moved.
    """
    y, sr = librosa.load(wav, sr=22050, mono=True)
    attacks = librosa.onset.onset_detect(y=y, sr=sr, units="time",
                                         backtrack=True, delta=0.2)
    moved = 0
    for n in inst.notes:
        near = attacks[(attacks >= n.start - max_early) & (attacks <= n.start + max_late)]
        if near.size and abs(near[-1] - n.start) > 0.005 and near[-1] < n.end:
            n.start = float(near[-1])
            moved += 1
    inst.notes.sort(key=lambda n: (n.start, n.pitch))
    return moved


#: How far Basic Pitch guitar notes sit late on the beat grid, after
#: snap_onsets. Measured on 7 reference tabs (tools/notes_eval.py,
#: 2026-12-01): matched notes were a median 0.28 sixteenth (15-60 ms) late,
#: so 33% landed one sixteenth late vs 13% early. Moving starts 30 ms
#: earlier put 60.8% of matched notes on the exact sixteenth, up from 54.6%.
GUITAR_EARLY_SEC = 0.03


def shift_starts(inst: pretty_midi.Instrument, seconds: float) -> None:
    """Move every note start earlier by a fixed time, in place.

    Used for the guitar (see :data:`GUITAR_EARLY_SEC`): after snap_onsets,
    Basic Pitch's guitar starts still sit a little late against the beat
    grid, so some round up to the next sixteenth on the sheet. Ends do not
    move; a start never goes below 0 s.

    Args:
        inst: a pitched track (real timing); changed in place.
        seconds: how much earlier, in seconds.
    """
    for n in inst.notes:
        n.start = max(0.0, n.start - seconds)


def merge_restrikes(inst: pretty_midi.Instrument, wav: Path,
                    window: float = 0.05) -> int:
    """Join false repeats of a held note back into it, in place.

    On a long distorted chord, Basic Pitch often starts the same pitches a
    second time while the chord still rings (Weatherman: a chord at
    1.02-1.60 s plus a copy at 1.36-1.60 s), so one chord shows as two
    short ones on the sheet. A real repeat has its own attack in the stem;
    a false one does not. A note is joined to the earlier note of the same
    pitch when that note still sounds at its start and the stem has no
    attack within ``window`` of it; the earlier note then lasts to the
    later of the two ends. Run it after snap_onsets, so real note starts
    sit on their attacks.

    Args:
        inst: a pitched track (real timing); changed in place.
        wav: the stem it was transcribed from.
        window: how near an attack must be to count, in seconds.

    Returns:
        How many notes were joined (and so removed).
    """
    y, sr = librosa.load(wav, sr=22050, mono=True)
    attacks = librosa.onset.onset_detect(y=y, sr=sr, units="time",
                                         backtrack=True, delta=0.2)
    kept: list[pretty_midi.Note] = []
    sounding: dict[int, pretty_midi.Note] = {}
    for n in sorted(inst.notes, key=lambda n: (n.start, n.pitch)):
        held = sounding.get(n.pitch)
        attacked = bool(np.any(np.abs(attacks - n.start) <= window))
        if held is not None and held.end > n.start and not attacked:
            held.end = max(held.end, n.end)
            continue
        kept.append(n)
        sounding[n.pitch] = n
    joined = len(inst.notes) - len(kept)
    inst.notes = kept
    return joined


# ------------------------------------------------------------------ chords

def chord_segments(wav: Path) -> list[tuple[float, float, str]]:
    """Name the chord at each moment of a stem with madmom's chord model.

    madmom's CNN chord features plus its CRF decoder give major/minor
    chord labels ("D:maj", "A#:min", "N" for none). On the Max Q guitar
    stems they match the roots Basic Pitch finds; they are used by
    ``chordfill`` to complete power chords.

    Args:
        wav: the stem audio (the guitar stem).

    Returns:
        (start, end, label) segments in time order.
    """
    from madmom.features.chords import (
        CNNChordFeatureProcessor,
        CRFChordRecognitionProcessor,
    )

    feats = CNNChordFeatureProcessor()(str(wav))
    return [(float(a), float(b), str(c))
            for a, b, c in CRFChordRecognitionProcessor()(feats)]


# ------------------------------------------------------------ pitched stems

def keep_strongest(inst: pretty_midi.Instrument) -> None:
    """Make a part monophonic: when notes overlap, keep the loudest."""
    notes = sorted(inst.notes, key=lambda n: (n.start, -n.velocity))
    out: list[pretty_midi.Note] = []
    for n in notes:
        if out and n.start < out[-1].end - 0.02:
            prev = out[-1]
            if n.velocity > prev.velocity:
                prev.end = n.start
                if prev.end - prev.start < 0.03:
                    out.pop()
                out.append(n)
            # else: drop the quieter overlapping note
            continue
        out.append(n)
    inst.notes = out


def transcribe_pitched(stem: str, wav: Path) -> pretty_midi.Instrument:
    from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
    from basic_pitch.inference import predict

    s = PITCHED[stem]
    _, midi, _ = predict(
        str(wav),
        build_icassp_2022_model_path(FilenameSuffix.onnx),
        onset_threshold=s.onset_threshold,
        frame_threshold=s.frame_threshold,
        minimum_note_length=s.min_note_ms,
        minimum_frequency=s.min_hz,
        maximum_frequency=s.max_hz,
        multiple_pitch_bends=False,
        melodia_trick=s.melodia_trick,
    )
    inst = pretty_midi.Instrument(program=s.program, name=stem)
    for src in midi.instruments:
        inst.notes.extend(src.notes)
    if s.mono:
        keep_strongest(inst)
    inst.notes.sort(key=lambda n: n.start)
    return inst


_DETTATO = None  # the dettato model, loaded once per run


def dettato_notes(tracks, stem: str) -> pretty_midi.Instrument:
    """One stem's notes from dettato's tracks.

    On a separated stem dettato's instrument names are only rough: guitar
    notes also land in "piano", "sax" and "synth bass" tracks (Weatherman's
    Drop D low Ds all went to synth bass; Demucs already took the real bass
    out). So every pitched track counts, and notes outside the stem's range
    are dropped.

    Args:
        tracks: dettato tracks (``name``, ``program``, ``is_drum`` and
            ``notes`` rows of start s, end s, MIDI pitch, velocity).
        stem: which stem's settings (range, program) to use.

    Returns:
        The notes, sorted by start, as one instrument named after the stem.
    """
    s = PITCHED[stem]
    # Rounded as Basic Pitch does, so 75 Hz keeps Drop D's low D2 (73 Hz):
    # the auto tuning counts those.
    lo = round(float(librosa.hz_to_midi(s.min_hz))) if s.min_hz else 0
    hi = round(float(librosa.hz_to_midi(s.max_hz))) if s.max_hz else 127
    inst = pretty_midi.Instrument(program=s.program, name=stem)
    for tr in tracks:
        if tr.is_drum:
            continue
        for start, end, pitch, vel in tr.notes:
            if lo <= pitch <= hi:
                inst.notes.append(pretty_midi.Note(int(min(max(vel, 1), 127)), int(pitch),
                                                   float(start), float(end)))
    inst.notes.sort(key=lambda n: (n.start, n.pitch))
    return inst


def transcribe_dettato(stem: str, wav: Path) -> pretty_midi.Instrument:
    """Transcribe a stem with dettato (GPU if there is one).

    Measured on the reference tabs' guitar (tools/FIDELITY.md): right
    56% vs 47% and found 65% vs 48% for Basic Pitch.
    """
    global _DETTATO
    from dettato import Dettato

    if _DETTATO is None:
        _DETTATO = Dettato.from_pretrained()
    return dettato_notes(_DETTATO.transcribe(str(wav)).tracks, stem)


# --------------------------------------------------------------- drum stem

def _band_onsets(S: np.ndarray, freqs: np.ndarray, lo: float, hi: float,
                 sr: int, hop: int, delta: float) -> tuple[np.ndarray, np.ndarray]:
    band = S[(freqs >= lo) & (freqs < hi)]
    env = librosa.onset.onset_strength(S=librosa.power_to_db(band),
                                       sr=sr, hop_length=hop)
    env = env / (env.max() + 1e-9)
    peaks = librosa.util.peak_pick(env, pre_max=3, post_max=3, pre_avg=10,
                                   post_avg=10, delta=delta, wait=4)
    return peaks, env[peaks]


def transcribe_drums_adtof(wav: Path, work: Path) -> pretty_midi.Instrument:
    """ADTOF model: kick, snare, hi-hat, toms, cymbals."""
    out = work / "adtof"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="3")
    subprocess.run([sys.executable, "-c", _ADTOF_RUNNER, str(wav), str(out)],
                   check=True, env=env, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    pm = pretty_midi.PrettyMIDI(str(out / f"{wav.name}.mid"))
    inst = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
    for src in pm.instruments:
        for n in src.notes:
            pitch = KICK if n.pitch == ADTOF_KICK else n.pitch
            inst.notes.append(pretty_midi.Note(n.velocity, pitch, n.start,
                                               max(n.end, n.start + 0.08)))
    inst.notes.sort(key=lambda n: n.start)
    return inst


def transcribe_drums_bands(wav: Path) -> pretty_midi.Instrument:
    """Simple kick/snare/hi-hat finder: onsets in 3 frequency bands."""
    y, sr = librosa.load(wav, sr=SR, mono=True)
    hop = 256
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    inst = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
    bands = [
        (KICK, 30, 120, 0.12),
        (SNARE, 180, 2500, 0.15),
        (HIHAT, 7000, 16000, 0.12),
    ]
    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)
    for note, lo, hi, delta in bands:
        peaks, strength = _band_onsets(S, freqs, lo, hi, sr, hop, delta)
        for f, st in zip(peaks, strength):
            t = float(times[f])
            vel = int(np.clip(40 + st * 87, 1, 127))
            inst.notes.append(pretty_midi.Note(vel, note, t, t + 0.08))
    inst.notes.sort(key=lambda n: n.start)
    return inst


# ------------------------------------------------------------------- tempo

def beats_from_downbeats(rows: np.ndarray) -> tuple[float, np.ndarray]:
    """Turn madmom's (time, beat number) rows into the sheet's beat grid.

    The sheet puts bar 2 at the first grid beat, so the grid must start
    on a downbeat (beat number 1). Beats before it are a pickup; dropping
    them is safe, because times before the first grid beat are placed by
    extrapolation and land in the empty first bar, on the right beat.

    Args:
        rows: madmom ``DBNDownBeatTrackingProcessor`` output, one
            (time, beat number) row per beat.

    Returns:
        (tempo in BPM from the median beat gap, beat times from the first
        downbeat on; all beats if none is numbered 1).
    """
    numbers = rows[:, 1].astype(int)
    first = int(np.argmax(numbers == 1)) if (numbers == 1).any() else 0
    beats = rows[first:, 0].astype(float)
    return 60.0 / float(np.median(np.diff(beats))), beats


def track_beats(audio: Path) -> tuple[float, np.ndarray]:
    """Find the song's beats and where its bars start, with madmom.

    librosa's beat tracker gave good beats but no bar lines, so the sheet
    guessed that its first beat was beat 1, and on Weatherman the chords
    "on 1 and 3" landed on odd sixteenths. madmom's downbeat model (RNN
    + DBN, 4/4) finds beats and downbeats; on Weatherman its downbeats
    sit within 50 ms of the guitar's real attacks.

    Args:
        audio: the song file (the full mix).

    Returns:
        (steady tempo in BPM, beat times in seconds starting at a downbeat).
    """
    from madmom.features.downbeats import (
        DBNDownBeatTrackingProcessor,
        RNNDownBeatProcessor,
    )

    act = RNNDownBeatProcessor()(str(audio))
    rows = DBNDownBeatTrackingProcessor(beats_per_bar=[4], fps=100)(act)
    return beats_from_downbeats(rows)


#: The sheet starts with one empty bar so the music begins on a bar line:
#: the first tracked beat is beat 4 (bar 2).
SHEET_OFFSET_BEATS = 4.0


def sheet_beat(t: float, beats: np.ndarray, steps_per_beat: int = 4) -> float:
    """Find where a real time lands on the sheet, in beats, snapped to 1/16.

    The sheet follows the real beats (a band speeds up and slows down), so
    a time maps to a beat by interpolating between the tracked beats, and
    past either end by the tempo of the first or last 8 beats. Then the
    empty first bar is added and the result snapped to the grid.

    Args:
        t: time in the real recording, in seconds.
        beats: tracked beat times from :func:`track_beats`.
        steps_per_beat: grid steps per beat (4 = sixteenth notes).

    Returns:
        Sheet position in beats from the start (never below 0).
    """
    idx = len(beats) - 1
    if t < beats[0]:
        pos = (t - beats[0]) / float(np.median(np.diff(beats[:8])))
    elif t > beats[-1]:
        pos = idx + (t - beats[-1]) / float(np.median(np.diff(beats[-8:])))
    else:
        pos = float(np.interp(t, beats, np.arange(len(beats), dtype=float)))
    step = 1.0 / steps_per_beat
    return round(max(0.0, pos + SHEET_OFFSET_BEATS) / step) * step


def sheet_bar(t: float, beats: np.ndarray) -> int:
    """Find which sheet bar (1-based, 4/4) a real time lands in.

    This is the bar number shown in the sheet MIDI, MuseScore, the .gp5
    and guitarz, so a user can name bars they see there.

    Args:
        t: time in the real recording, in seconds.
        beats: tracked beat times from :func:`track_beats`.

    Returns:
        The bar number.
    """
    return int(sheet_beat(t, beats) // 4) + 1


def to_grid(pm: pretty_midi.PrettyMIDI, beats: np.ndarray, tempo: float,
            steps_per_beat: int = 4) -> pretty_midi.PrettyMIDI:
    """Make a sheet-music copy: follow the real beats (a band speeds up
    and slows down), map them onto one steady tempo, and snap every note
    to the nearest 1/16 note (4 steps per beat)."""
    spb = 60.0 / tempo
    step = 1.0 / steps_per_beat

    def snap(t: float) -> float:
        return sheet_beat(t, beats, steps_per_beat)

    out = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    for inst in pm.instruments:
        g = pretty_midi.Instrument(program=inst.program, is_drum=inst.is_drum,
                                   name=inst.name)
        seen: set[tuple[int, float]] = set()
        for n in inst.notes:
            b0 = snap(n.start)
            b1 = b0 + step if inst.is_drum else max(snap(n.end), b0 + step)
            if (n.pitch, b0) in seen:
                continue
            seen.add((n.pitch, b0))
            g.notes.append(pretty_midi.Note(n.velocity, n.pitch,
                                            b0 * spb, b1 * spb))
        if not inst.is_drum:
            # Cut a note where the next same-pitch note starts.
            by_pitch: dict[int, list[pretty_midi.Note]] = {}
            for n in sorted(g.notes, key=lambda n: n.start):
                prev = by_pitch.get(n.pitch)
                if prev and prev[-1].end > n.start:
                    prev[-1].end = n.start
                by_pitch.setdefault(n.pitch, []).append(n)
        g.notes.sort(key=lambda n: n.start)
        out.instruments.append(g)
    # Chord names (text events) and lyrics go on the grid with the notes.
    out.text_events = [pretty_midi.Text(t.text, snap(t.time) * spb)
                       for t in pm.text_events]
    out.lyrics = [pretty_midi.Lyric(t.text, snap(t.time) * spb) for t in pm.lyrics]
    return out


# --------------------------------------------------------------- companion

def beat_times(beats: np.ndarray, count: int) -> list[float]:
    """Give the real time of every sheet beat, for guitarz to follow.

    The tab runs at one steady tempo, the recording does not. guitarz plays
    a stem under the tab and keeps it in time by looking up where each
    sheet beat is in the recording. This is the inverse of
    :func:`sheet_beat`: sheet beat 4 (bar 2) is the first tracked beat, and
    before and after the tracked beats the times follow the same edge tempo
    (median gap of the first or last 8 beats).

    Args:
        beats: tracked beat times from :func:`track_beats`.
        count: how many sheet beats to give, from beat 0 (bar 1).

    Returns:
        ``count`` times in seconds; the first ones can be below 0.
    """
    off = int(SHEET_OFFSET_BEATS)
    first = float(np.median(np.diff(beats[:8])))
    last = float(np.median(np.diff(beats[-8:])))
    times = []
    for j in range(count):
        i = j - off
        if i < 0:
            times.append(float(beats[0] + i * first))
        elif i < len(beats):
            times.append(float(beats[i]))
        else:
            times.append(float(beats[-1] + (i - len(beats) + 1) * last))
    return times


def encode_mp3(src: Path, dest: Path) -> None:
    """Encode audio to a 128 kb/s MP3 with ffmpeg.

    Stems are 44.1 kHz WAV files of ~40 MB each; as MP3 they are ~4 MB,
    small enough to stream to an iPad over Wi-Fi, and every browser plays
    MP3.

    Args:
        src: any audio file ffmpeg reads.
        dest: the MP3 to write (replaced).
    """
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vn",
                    "-codec:a", "libmp3lame", "-b:a", "128k", str(dest)], check=True)


def write_companion(out: Path, name: str, beats: np.ndarray, tempo: int,
                    count: int, song: Path, stems: dict[str, Path]) -> list[Path]:
    """Write what guitarz needs to play the recording under the tab.

    ``<name>.sync.json`` holds the real time of every sheet beat
    (:func:`beat_times`); ``<name>.stems/`` holds the whole song as
    ``mix.mp3`` and one MP3 per stem. An MP3 newer than its source is kept,
    because encoding takes a few seconds a stem and stems rarely change.

    Args:
        out: the song's output folder.
        name: the song's file name, without extension.
        beats: tracked beat times.
        tempo: the sheet's steady tempo (BPM), as in the .gp5.
        count: how many sheet beats the tab spans.
        song: the original song file.
        stems: stem name -> WAV, only the stems worth playing along with.

    Returns:
        The two paths written: the JSON file and the stems folder.
    """
    sync = out / f"{name}.sync.json"
    sync.write_text(json.dumps({"version": 1, "tempo": tempo,
                                "beats": [round(t, 4) for t in beat_times(beats, count)]}))
    folder = out / f"{name}.stems"
    folder.mkdir(exist_ok=True)
    for stem, src in [("mix", song), *sorted(stems.items())]:
        dest = folder / f"{stem}.mp3"
        if dest.exists() and dest.stat().st_mtime >= Path(src).stat().st_mtime:
            continue
        encode_mp3(src, dest)
    return [sync, folder]


def copy_companion(paths: list[Path], dest: Path) -> None:
    """Copy the companion files (a file and a folder) into ``dest``.

    Args:
        paths: what :func:`write_companion` returned.
        dest: the folder the tab was copied to.
    """
    for p in paths:
        if p.is_dir():
            shutil.copytree(p, dest / p.name, dirs_exist_ok=True)
        elif p.is_file():
            shutil.copy2(p, dest / p.name)


# ----------------------------------------------------------------- preview

def render_preview(pm: pretty_midi.PrettyMIDI, path: Path, sr: int = 22050) -> None:
    """Plain-tone audio of the MIDI, to check the notes by ear."""
    import soundfile as sf

    length = int((pm.get_end_time() + 1.0) * sr)
    mix = np.zeros(length, dtype=np.float32)
    rng = np.random.default_rng(0)
    for inst in pm.instruments:
        if inst.is_drum:
            for n in inst.notes:
                i = int(n.start * sr)
                k = int(0.06 * sr)
                t = np.arange(k) / sr
                env = np.exp(-t * 60)
                if n.pitch == KICK:
                    hit = np.sin(2 * np.pi * (60 + 80 * np.exp(-t * 40)) * t) * env
                elif n.pitch == SNARE:
                    hit = rng.standard_normal(k) * env * 0.5
                elif n.pitch == TOM:
                    hit = np.sin(2 * np.pi * (110 + 60 * np.exp(-t * 30)) * t) * env * 0.8
                elif n.pitch == CYMBAL:
                    k = int(0.4 * sr)
                    t = np.arange(k) / sr
                    hit = np.diff(rng.standard_normal(k + 1)) * np.exp(-t * 8) * 0.12
                else:
                    hit = np.diff(rng.standard_normal(k + 1)) * np.exp(-t * 150) * 0.2
                seg = hit[: max(0, min(k, length - i))] * n.velocity / 127
                mix[i : i + seg.size] += seg
        else:
            mono = pretty_midi.PrettyMIDI()
            mono.instruments.append(inst)
            y = mono.synthesize(fs=sr).astype(np.float32)[:length]
            mix[: y.size] += y * 0.3
    mix /= max(1e-9, float(np.abs(mix).max())) / 0.9
    sf.write(str(path), mix, sr)


# -------------------------------------------------------------------- main

def add_lyrics(inst: pretty_midi.Instrument, wav: Path, words_path: Path,
               given: Path | None = None) -> list[pretty_midi.Lyric]:
    """Hear the words of the vocal stem and rebuild the vocal notes from them.

    Whisper's words (see :mod:`lyrics`) are split into syllables; the vocal
    track is replaced by one note per syllable at the pitch Basic Pitch
    heard, so Guitar Pro's in-order lyrics land on the right notes. The
    words are also saved as JSON for checking by hand.

    Args:
        inst: the vocal track (Basic Pitch notes); changed in place.
        wav: the vocal stem.
        words_path: where to save the words used.
        given: a word list (JSON) to use instead of Whisper, such as a
            hand-corrected copy of ``words_path``.

    Returns:
        One MIDI lyric event per syllable; empty when Whisper is missing or
        heard nothing (the vocal notes are then left as they were).
    """
    import json

    import lyrics as ly

    if given is not None:
        words = json.loads(given.read_text())
        log(f"vocals: words from {given} (not Whisper)")
    else:
        words = ly.transcribe_words(wav)
    if words is None:
        log(f"vocals: no Whisper venv at {ly.WHISPER_PYTHON}; lyrics skipped")
        return []
    sylls = ly.syllable_times(words)
    notes = ly.vocal_notes(sylls, inst.notes, velocity=max((n.velocity for n in inst.notes), default=80))
    if not notes:
        log("vocals: Whisper heard no words; lyrics skipped")
        return []
    if given is None or given.resolve() != words_path.resolve():
        words_path.write_text(json.dumps(words, indent=1))
    log(f"vocals: {len(words)} words, {len(sylls)} syllables -> one note each "
        f"(was {len(inst.notes)} notes); words in {words_path.name}")
    inst.notes = notes
    return ly.midi_lyrics(sylls)


def write_single(inst: pretty_midi.Instrument, tempo: float, path: Path) -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    pm.instruments.append(inst)
    pm.write(str(path))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song", type=Path, help="audio file (mp3, wav, m4a, ...)")
    ap.add_argument("-o", "--out", type=Path, default=None,
                    help="output folder (default: out/<song name>)")
    ap.add_argument("--stems-dir", type=Path, default=None,
                    help="use stems from this folder; skip the split")
    ap.add_argument("--model", default="htdemucs_6s",
                    help="Demucs model (default: htdemucs_6s)")
    ap.add_argument("--only", nargs="+", choices=STEM_NAMES,
                    help="only convert these stems")
    ap.add_argument("--preview", action="store_true",
                    help="also write plain-tone WAVs of the MIDI to check by ear")
    ap.add_argument("--drums", choices=("adtof", "bands"), default="adtof",
                    help="drum engine: adtof (trained model, default) or "
                         "bands (simple, kick/snare/hat only)")
    ap.add_argument("--tuning", choices=("auto", "standard", "dropd", "dsharp"),
                    default="auto",
                    help="guitar/bass tuning in the .gp5 (default: auto; "
                         "dsharp = all strings a half step down)")
    from gp5export import LEAD_ZONE_FRETS, LEAD_ZONE_HELP, lead_zone_arg
    ap.add_argument("--lead-zone", type=lead_zone_arg, default=LEAD_ZONE_FRETS,
                    metavar="LOW-HIGH|off", help=LEAD_ZONE_HELP)
    ap.add_argument("--gps", type=Path, default=None,
                    help="guitarz collection root (e.g. ~/gps): copy the .gp5 "
                         "into its tuning folder (Standard, DropD or D#)")
    ap.add_argument("--gp5-dir", type=Path, default=None,
                    help="also copy the .gp5 here, e.g. ~/gps/DropD for guitarz")
    ap.add_argument("--guitar-notes", choices=("basic-pitch", "dettato"),
                    default="dettato",
                    help="note finder for the guitar stem (default: dettato, which "
                         "finds more right notes and needs a GPU to be fast)")
    ap.add_argument("--no-gate", action="store_true",
                    help="keep notes found where a stem is near silent "
                         "(default: drop them as Demucs bleed)")
    ap.add_argument("--no-onset-snap", action="store_true",
                    help="keep Basic Pitch's note starts (default: move late "
                         "starts back to the attack in the stem)")
    ap.add_argument("--no-restrike-merge", action="store_true",
                    help="keep repeats of a held note that have no attack in "
                         "the stem (default: join them into the held note)")
    ap.add_argument("--no-chord-fill", action="store_true",
                    help="keep only the guitar notes Basic Pitch heard (default: "
                         "complete power chords where it heard only root/fifth)")
    ap.add_argument("--no-lyrics", action="store_true",
                    help="do not hear the words with Whisper (default: rebuild the "
                         "vocal notes one per sung syllable and write the lyrics "
                         "into the tab; skipped when no Whisper venv is found)")
    ap.add_argument("--words", type=Path, default=None,
                    help="use this word list (JSON, like <song>.words.json, e.g. "
                         "corrected by hand) instead of hearing the words with Whisper")
    ap.add_argument("--no-companion", action="store_true",
                    help="do not write <song>.sync.json and <song>.stems/ "
                         "(guitarz uses them to play the recording under the tab)")
    ap.add_argument("--no-lead-split", action="store_true",
                    help="keep one guitar track (default: find solos and move "
                         "their C#4-and-up notes to a Lead Guitar track)")
    args = ap.parse_args(argv)

    song = args.song.resolve()
    if not song.is_file():
        ap.error(f"no such file: {song}")
    out = (args.out or Path("out") / song.stem).resolve()
    out.mkdir(parents=True, exist_ok=True)

    if args.stems_dir:
        stems = find_stems(args.stems_dir.resolve(), out)
    else:
        stems = split_song(song, out, args.model)

    tempo, beats = track_beats(song)
    log(f"tempo estimate: {tempo:.1f} BPM")

    combined = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    midi_dir = out / "midi"
    midi_dir.mkdir(exist_ok=True)
    # split_parts starts from *.orig.* backups; after a fresh run they are
    # stale and would bring old notes back, so remove them.
    for old in [*out.glob("*.orig.*"), *midi_dir.glob("*.orig.*")]:
        old.unlink()

    played: dict[str, Path] = {}  # stems worth playing along with in guitarz
    sung_lyrics: list[pretty_midi.Lyric] = []
    # With dettato on the guitar, Basic Pitch's guitar notes still decide
    # the tuning: the low-note rule was measured on them, and dettato's low
    # notes moved 6 of 24 songs to another tuning (tools/FIDELITY.md).
    tuning_guitar: pretty_midi.Instrument | None = None
    for stem in STEM_NAMES:
        if stem not in stems or (args.only and stem not in args.only):
            continue
        wav = stems[stem]
        if is_silent(wav):
            log(f"{stem}: silent, skipped")
            continue
        log(f"{stem}: transcribing ...")
        if stem == "drums":
            inst = (transcribe_drums_adtof(wav, out) if args.drums == "adtof"
                    else transcribe_drums_bands(wav))
        elif stem == "guitar" and args.guitar_notes == "dettato":
            inst = transcribe_dettato(stem, wav)
            if args.tuning == "auto":
                tuning_guitar = transcribe_pitched(stem, wav)
                if not args.no_gate:
                    gate_notes(tuning_guitar, wav)
        else:
            inst = transcribe_pitched(stem, wav)
        # dettato's own clean-up places its notes: snap, join and shift
        # made them worse (tools/FIDELITY.md), so only the gate runs.
        bp_fixes = stem != "drums" and not (stem == "guitar" and args.guitar_notes == "dettato")
        if not args.no_gate:
            dropped = gate_notes(inst, wav)
            if dropped:
                log(f"{stem}: dropped {dropped} bleed notes (stem near silent)")
            if not inst.notes:
                log(f"{stem}: only bleed, skipped")
                continue
        if bp_fixes and not args.no_onset_snap:
            moved = snap_onsets(inst, wav)
            log(f"{stem}: moved {moved} late note starts to their attacks")
        if bp_fixes and not args.no_restrike_merge:
            joined = merge_restrikes(inst, wav)
            log(f"{stem}: joined {joined} false repeats into held notes")
        if stem == "guitar" and bp_fixes and not args.no_onset_snap:
            # Measured order: snap, join, then this shift (tools/notes_eval.py).
            shift_starts(inst, GUITAR_EARLY_SEC)
        if stem == "vocals" and not args.no_lyrics:
            sung_lyrics = add_lyrics(inst, wav, out / f"{song.stem}.words.json", args.words)
        write_single(inst, tempo, midi_dir / f"{stem}.mid")
        played[stem] = wav
        combined.instruments.append(inst)
        log(f"{stem}: {len(inst.notes)} notes -> midi/{stem}.mid")

    combined.lyrics = sung_lyrics

    guitar = next((i for i in combined.instruments if i.name == "guitar"), None)
    if guitar is not None and not args.no_lead_split:
        from split_parts import DEFAULT_MIN_PITCH, find_lead_sections, split_instrument

        sections = find_lead_sections(guitar, beats)
        if sections:
            rhythm, lead = split_instrument(guitar, beats, sections, DEFAULT_MIN_PITCH)
            k = combined.instruments.index(guitar)
            combined.instruments[k:k + 1] = [rhythm, lead]
            two = pretty_midi.PrettyMIDI(initial_tempo=tempo)
            two.instruments = [rhythm, lead]
            two.write(str(midi_dir / "guitar.mid"))
            bars = ", ".join(f"{a}-{b}" for a, b in sections)
            log(f"lead guitar: bars {bars} ({len(lead.notes)} notes, C#4 and up)")
        else:
            log("lead guitar: no lead sections found")

    from gp5export import TUNING_FOLDERS, TUNINGS, song_tuning

    # Decide the tuning once, from the notes Basic Pitch heard. Counting
    # after the chord fill is circular: a Drop D guess makes the fill write
    # low D power chords, which then "prove" Drop D (Hells Bells).
    if tuning_guitar is not None and tuning_guitar.notes:
        heard = pretty_midi.PrettyMIDI(initial_tempo=tempo)
        heard.instruments = [tuning_guitar]
        tuning = song_tuning(heard, args.tuning)
    else:
        tuning = song_tuning(combined, args.tuning)

    rhythm_name = next((i.name for i in combined.instruments
                        if i.name in ("rhythm guitar", "guitar")), None)
    segments = chord_segments(stems["guitar"]) if rhythm_name else []
    if segments:
        from chordfill import chord_changes

        # Chord names ride along as MIDI text events: the sheet, the .gp5
        # (as chord markers on the rhythm part) and split_parts keep them.
        combined.text_events = [pretty_midi.Text(name, t)
                                for t, name in chord_changes(segments)]
        log(f"chord names: {len(combined.text_events)} changes")
    if rhythm_name and not args.no_chord_fill:
        import chordfill

        rhythm = next(i for i in combined.instruments if i.name == rhythm_name)
        added = chordfill.fill_power_chords(rhythm, segments, TUNINGS[tuning][-1])
        log(f"{rhythm_name}: added {added} power-chord notes (chord model)")
        if not args.no_restrike_merge:
            # A stray fifth heard inside a held chord becomes a whole chord
            # copy here; join those copies into the held chord.
            joined = merge_restrikes(rhythm, stems["guitar"])
            log(f"{rhythm_name}: joined {joined} false repeats into held chords")
        gtrs = pretty_midi.PrettyMIDI(initial_tempo=tempo)
        gtrs.instruments = [i for i in combined.instruments if "guitar" in i.name]
        gtrs.write(str(midi_dir / "guitar.mid"))

    all_path = out / f"{song.stem}.mid"
    combined.write(str(all_path))
    grid_path = out / f"{song.stem}_sheet.mid"
    sheet = to_grid(combined, beats, round(tempo))
    sheet.write(str(grid_path))
    log(f"sheet-music copy (on the beat grid): {grid_path}")

    from gp5export import write_gp5

    how = "auto" if args.tuning == "auto" else "forced"
    log(f"tuning: {TUNING_FOLDERS[tuning]} ({how})")
    gp5_path = write_gp5(sheet, out / f"{song.stem}.gp5", song.stem, tuning,
                         lead_zone=args.lead_zone)
    log(f"Guitar Pro 5 tab: {gp5_path}")
    companion: list[Path] = []
    if not args.no_companion:
        count = int(np.ceil(sheet.get_end_time() * round(tempo) / 60)) + 8
        companion = write_companion(out, song.stem, beats, round(tempo), count,
                                    song, played)
        log(f"guitarz companion: {companion[0].name}, {companion[1].name}/"
            f" ({', '.join(['mix', *sorted(played)])})")
    dests = []
    if args.gp5_dir:
        dests.append(args.gp5_dir)
    if args.gps:
        dests.append(args.gps / TUNING_FOLDERS[tuning])
    for d in dests:
        dest = d.expanduser().resolve()
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(gp5_path, dest / gp5_path.name)
        copy_companion(companion, dest)
        log(f"copied tab to {dest / gp5_path.name}")
    if args.preview:
        pdir = out / "preview"
        pdir.mkdir(exist_ok=True)
        for inst in combined.instruments:
            one = pretty_midi.PrettyMIDI(initial_tempo=tempo)
            one.instruments.append(inst)
            render_preview(one, pdir / f"{inst.name}.wav")
        render_preview(combined, pdir / "all.wav")
        log(f"preview: {pdir}")
    log(f"done: {all_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
