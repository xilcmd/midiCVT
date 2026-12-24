"""Tests for lyrics: Whisper words -> one vocal note per syllable -> GP5 lyrics.

Guitar Pro stores lyrics as plain text (words split by spaces, syllables by
hyphens) and hands the syllables out, in order, to the notes of one track.
It stores no times. Our Basic Pitch vocal track has far fewer notes than
sung syllables (Weatherman: 184 notes, ~258 syllables), so the text would
drift. Instead the vocal notes are rebuilt from the syllables: one note per
syllable, at the time Whisper heard it, with the pitch the singer sang.
"""

from __future__ import annotations

import itertools

import pretty_midi
import pytest

import lyrics as ly

# ------------------------------------------------------------- syllables

@pytest.mark.parametrize(("word", "parts"), [
    ("weatherman,", ["weath", "er", "man"]),
    ("best", ["best"]),
    ("I", ["I"]),
    ("can.", ["can"]),
    ("Yesterday", ["Yes", "ter", "day"]),
])
def test_syllables(word: str, parts: list[str]) -> None:
    """Words split where a dictionary hyphenates them; punctuation is
    dropped, letter case kept."""
    assert ly.syllables(word) == parts


def test_syllables_of_a_word_with_no_letters() -> None:
    """A stray "--" or "..." from Whisper is no syllable at all."""
    assert ly.syllables("...") == []


def _words() -> list[dict]:
    """Two Whisper words: "weatherman" 1.0-1.6 s, "best" 2.0-2.3 s."""
    return [{"start": 1.0, "end": 1.6, "word": "weatherman"},
            {"start": 2.0, "end": 2.3, "word": "best"}]


def test_syllable_times_split_a_word_evenly() -> None:
    """A 3-syllable word sung over 0.6 s gives syllables 0.2 s apart; the
    last syllable of each word is marked as the word's end."""
    out = ly.syllable_times(_words())
    assert [(round(s.start, 2), s.text, s.word_end) for s in out] == [
        (1.0, "weath", False), (1.2, "er", False), (1.4, "man", True),
        (2.0, "best", True)]


# ----------------------------------------------------------- vocal notes

def _sung(*notes: tuple[float, float, int]) -> list[pretty_midi.Note]:
    """Basic Pitch vocal notes from (start, end, pitch)."""
    return [pretty_midi.Note(80, p, a, b) for a, b, p in notes]


def test_one_note_per_syllable_with_the_sung_pitch() -> None:
    """Each syllable becomes one note at its own start, with the pitch of
    the sung note it overlaps most."""
    sung = _sung((0.95, 1.35, 62), (1.35, 1.7, 64), (1.95, 2.4, 60))
    notes = ly.vocal_notes(ly.syllable_times(_words()), sung)
    assert [(round(n.start, 2), n.pitch) for n in notes] == [
        (1.0, 62), (1.2, 62), (1.4, 64), (2.0, 60)]


def test_vocal_note_ends_before_the_next_syllable() -> None:
    """A note lasts to its syllable's end, never past the next syllable."""
    sung = _sung((0.9, 2.5, 62))
    notes = ly.vocal_notes(ly.syllable_times(_words()), sung)
    assert all(a.end <= b.start + 1e-9 for a, b in itertools.pairwise(notes))
    assert round(notes[-1].end, 2) == 2.3


def test_syllable_without_a_sung_note_takes_the_nearest_pitch() -> None:
    """Whisper hears a word where Basic Pitch found no note: the note
    takes the pitch of the nearest sung note, so no syllable is lost."""
    sung = _sung((0.9, 1.7, 62))
    notes = ly.vocal_notes(ly.syllable_times(_words()), sung)
    assert len(notes) == 4
    assert notes[-1].pitch == 62


# ----------------------------------------------------------- MIDI lyrics

def test_midi_lyrics_use_the_karaoke_hyphen() -> None:
    """MIDI lyric events carry one syllable each; a trailing hyphen means
    the word goes on (the usual karaoke-file convention)."""
    events = ly.midi_lyrics(ly.syllable_times(_words()))
    assert [(e.text, round(e.time, 2)) for e in events] == [
        ("weath-", 1.0), ("er-", 1.2), ("man", 1.4), ("best", 2.0)]


def test_lyric_text_joins_syllables_for_guitar_pro() -> None:
    """Guitar Pro text: syllables of a word joined by hyphens, words by
    spaces."""
    assert ly.lyric_text(["weath-", "er-", "man", "best"]) == "weath-er-man best"


def test_lyric_text_joins_two_syllables_that_share_a_beat() -> None:
    """Two syllables snapped onto the same beat must not become two
    syllables in the text (Guitar Pro would put the second on the next
    note): they are written together."""
    assert ly.beat_text(["weath-", "er-"]) == "weather-"
    assert ly.beat_text(["I", "wan-"]) == "Iwan-"


# ------------------------------------------------------- merging two passes

def _w(start: float, word: str, p: float = 0.9) -> dict:
    """A Whisper word lasting 0.3 s."""
    return {"start": start, "end": start + 0.3, "word": word, "p": p}


def test_merge_keeps_filtered_words_and_fills_gaps() -> None:
    """Whisper's speech filter (VAD) cut "I wanna be a weatherman" at
    bars 106-109 of Weatherman; the unfiltered pass heard it. The merge
    keeps every filtered word and adds unfiltered words where the filtered
    pass heard nothing within 0.6 s."""
    vad = [_w(10.0, "do"), _w(10.4, "the"), _w(16.0, "best")]
    raw = [_w(10.05, "do"), _w(13.0, "I"), _w(13.5, "wanna"), _w(16.1, "vest")]
    out = ly.merge_words(vad, raw)
    assert [w["word"] for w in out] == ["do", "the", "I", "wanna", "best"]


def test_merge_drops_unsure_gap_words() -> None:
    """Unfiltered words below 50% confidence are guesses in near silence
    ("show ya" at 0.1-0.2 on Weatherman's outro) and are left out."""
    out = ly.merge_words([_w(10.0, "do")], [_w(14.0, "show", 0.1), _w(15.0, "oh", 0.9)])
    assert [w["word"] for w in out] == ["do", "oh"]


def test_merge_drops_repeated_words() -> None:
    """The unfiltered pass can repeat a word at the same time ("oh, oh"
    twice at 107.5 s); a repeat within 0.1 s is dropped."""
    out = ly.merge_words([], [_w(5.0, "oh,"), _w(5.05, "oh,"), _w(5.6, "oh")])
    assert [round(w["start"], 2) for w in out] == [5.0, 5.6]


def test_words_with_the_same_start_still_make_valid_notes() -> None:
    """Whisper can give two words the same start (9 of 22 songs crashed on
    a zero-length note). Syllable starts are kept strictly increasing, so
    every vocal note has a length and no syllable is lost."""
    words = [{"start": 5.0, "end": 5.0, "word": "a"},
             {"start": 5.0, "end": 5.4, "word": "day"},
             {"start": 5.0, "end": 5.2, "word": "in"}]
    sylls = ly.syllable_times(words)
    starts = [s.start for s in sylls]
    assert all(b > a for a, b in itertools.pairwise(starts))
    notes = ly.vocal_notes(sylls, _sung((4.9, 5.6, 62)))
    assert len(notes) == 3
    assert all(n.end > n.start for n in notes)


def test_merge_drops_a_lone_invented_word() -> None:
    """Whisper invents a lone word in a quiet intro ("you." at 1.8 s, then
    nothing for 28 s, on 4 of 22 songs); it would push every syllable one
    note early. A word with no other word within 8 s on either side is
    dropped."""
    vad = [_w(1.8, "you."), _w(29.5, "Is"), _w(29.9, "hidden"), _w(30.2, "underground")]
    out = ly.merge_words(vad, [])
    assert [w["word"] for w in out] == ["Is", "hidden", "underground"]


def test_merge_keeps_a_short_line_with_neighbors() -> None:
    """Two words a few seconds apart are not lone: both stay."""
    out = ly.merge_words([_w(10.0, "Hey"), _w(15.0, "you")], [])
    assert [w["word"] for w in out] == ["Hey", "you"]
