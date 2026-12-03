"""Compare a midiCVT .gp5 with a reference tab (GP3-5 or GP7/8 .gp), beat by beat.

Both tabs become note onsets on a quarter-note timeline, per part (guitar,
bass, drums). The reference is aligned to ours with dynamic time warping
over beats, so 2/4 bars, pickups, and small tempo-map differences do not
break the match. Notes match when the pitch (or drum kind) is the same and
the onset is within one 1/16 note.

Usage: compare_beats.py OURS.gp5 REFERENCE.(gp|gp3|gp4|gp5) [ref track filters]
Reference track parts are guessed from names: "bass", "drum", "guitar";
tracks whose name contains a word given after the paths are skipped.
"""

from __future__ import annotations

import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import guitarpro as gp

DRUM_KIND = {35: "kick", 36: "kick", 37: "snare", 38: "snare", 40: "snare",
             42: "hihat", 44: "hihat", 46: "hihat",
             49: "cymbal", 51: "cymbal", 52: "cymbal", 53: "cymbal", 55: "cymbal", 57: "cymbal", 59: "cymbal",
             91: "snare", 92: "hihat", 93: "cymbal", 94: "cymbal", 95: "cymbal", 96: "cymbal",
             97: "cymbal", 98: "cymbal", 127: "cymbal",
             41: "tom", 43: "tom", 45: "tom", 47: "tom", 48: "tom", 50: "tom"}


def skipped(name: str, skip: list[str]) -> bool:
    """"=Name" skips exactly that track; a plain word skips any name holding it."""
    n = name.lower()
    return any(n == s[1:].lower() if s.startswith("=") else s.lower() in n for s in skip)


#: Track names that are never guitar or bass, even with guitar tuning.
NOT_STRINGS = ("vocal", "voice", "piano", "other", "synth", "key", "organ", "string", "lyric")


def by_strings(name: str, count: int, skip: list[str]) -> str | None:
    """Class a player-named track ("Alex Lifeson") by its string count."""
    if skipped(name, skip) or any(w in name.lower() for w in NOT_STRINGS):
        return None
    return {6: "guitar", 7: "guitar", 4: "bass", 5: "bass"}.get(count)


def part_of(name: str, perc: bool, skip: list[str]) -> str | None:
    n = name.lower()
    if skipped(name, skip):
        return None
    if perc or "drum" in n:
        return "drums"
    if "bass" in n:
        return "bass"
    if "guitar" in n:
        return "guitar"
    return None


def bar_order(headers) -> list[int]:
    """Play order of bar indexes with repeats and 1st/2nd endings unfolded.

    pyguitarpro: ``repeatClose`` = how many more times to play the section
    (-1 = no repeat), ``repeatAlternative`` = bit mask of the passes an
    ending bar is played on.
    """
    order, i, start, passno, jumps = [], 0, 0, 1, {}
    n = len(headers)
    while i < n and len(order) < 20 * n:
        h = headers[i]
        if h.isRepeatOpen and start != i:
            start, passno = i, 1
        alt = h.repeatAlternative
        if alt and not alt & (1 << (passno - 1)):
            i += 1
            continue
        order.append(i)
        if h.repeatClose > 0 and jumps.get(i, 0) < h.repeatClose:
            jumps[i] = jumps.get(i, 0) + 1
            passno += 1
            i = start
            continue
        i += 1
    return order


def read_gp(path: str, skip: list[str]):
    """pyguitarpro (GP3-5): part -> list of (quarter position, pitch).

    Repeats are unfolded (see :func:`bar_order`), so positions follow the
    recording. Tracks named after players are classed by string count.
    """
    s = gp.parse(path)
    out = defaultdict(list)
    order = bar_order(s.measureHeaders)
    starts, pos = {}, 0.0
    play_start = []
    for k in order:
        h = s.measureHeaders[k]
        play_start.append((k, pos))
        pos += h.timeSignature.numerator * 4 / h.timeSignature.denominator.value
    for t in s.tracks:
        part = part_of(t.name, t.isPercussionTrack, skip)
        if part is None:
            part = by_strings(t.name, len(t.strings), skip)
        if part is None:
            continue
        for k, bar_pos in play_start:
            m = t.measures[k]
            for v in m.voices:
                for b in v.beats:
                    p0 = bar_pos + (b.start - m.header.start) / 960
                    for n in b.notes:
                        if n.type in (gp.NoteType.tie, gp.NoteType.dead):
                            continue
                        p = n.value if part == "drums" else t.strings[n.string - 1].value + n.value
                        out[part].append((p0, p))
    return out, [t.name for t in s.tracks]


NV = {"Whole": 4, "Half": 2, "Quarter": 1, "Eighth": .5, "16th": .25, "32nd": .125, "64th": .0625, "128th": .03125}


def read_gpif(path: str, skip: list[str]):
    """GP7/8 .gp (zip + score.gpif): part -> list of (quarter position, pitch)."""
    r = ET.fromstring(zipfile.ZipFile(path).read("Content/score.gpif"))
    bars = {b.get("id"): b for b in r.find("Bars")}
    voices = {v.get("id"): v for v in r.find("Voices")}
    beats = {b.get("id"): b for b in r.find("Beats")}
    notes = {n.get("id"): n for n in r.find("Notes")}
    rhythms = {}
    for x in r.find("Rhythms"):
        d = NV[x.findtext("NoteValue")]
        dot = x.find("AugmentationDot")
        if dot is not None:
            d *= {1: 1.5, 2: 1.75}[int(dot.get("count"))]
        tup = x.find("PrimaryTuplet")
        if tup is not None:
            d *= int(tup.get("den")) / int(tup.get("num"))
        rhythms[x.get("id")] = d
    tracks = list(r.find("Tracks"))
    parts = []
    for t in tracks:
        name = (t.findtext("Name") or "").strip()
        tun = t.find(".//Property[@name='Tuning']/Pitches")
        perc = tun is not None and set(tun.text.split()) == {"0"}
        part = part_of(name, perc, skip)
        if part is None and tun is not None:
            part = by_strings(name, len(tun.text.split()), skip)
        parts.append(part)
    out = defaultdict(list)
    start = 0.0
    for m in r.find("MasterBars"):
        num, den = map(int, m.findtext("Time").split("/"))
        length = num * 4 / den
        for ti, bid in enumerate(m.findtext("Bars").split()):
            part = parts[ti]
            if part is None:
                continue
            for vid in bars[bid].findtext("Voices").split():
                if vid == "-1":
                    continue
                pos = start
                for beid in voices[vid].findtext("Beats").split():
                    be = beats[beid]
                    grace = be.find("GraceNotes") is not None
                    for nid in (be.findtext("Notes") or "").split():
                        n = notes[nid]
                        tie = n.find("Tie")
                        if tie is not None and tie.get("destination") == "true":
                            continue
                        midi = n.find(".//Property[@name='Midi']/Number")
                        if midi is not None:
                            out[part].append((pos, int(midi.text)))
                    if not grace:
                        pos += rhythms[be.find("Rhythm").get("ref")]
        start += length
    return out, [(t.findtext("Name") or "").strip() for t in tracks]


def by_beat(notes, key):
    """beat index -> Counter of (sixteenth in beat, key(pitch))."""
    out = defaultdict(Counter)
    for pos, p in notes:
        s = round(pos * 4)
        out[s // 4][(s % 4, key(p))] += 1
    return out


def match_beats(a: Counter, b: Counter) -> int:
    hit = 0
    b = b.copy()
    for (st, p), c in a.items():
        for _ in range(c):
            for d in (0, -1, 1):
                if b[(st + d, p)] > 0:
                    b[(st + d, p)] -= 1
                    hit += 1
                    break
    return hit


def dtw(o: dict, r: dict, n_o: int, n_r: int):
    """Align our beats to reference beats; returns {ref beat: our beat}."""
    def sim(i, j):
        a, b = o.get(i, Counter()), r.get(j, Counter())
        la, lb = sum(a.values()), sum(b.values())
        if la + lb == 0:
            return 0.6
        return 2 * match_beats(a, b) / (la + lb)
    INF = float("inf")
    D = [[INF] * (n_r + 1) for _ in range(n_o + 1)]
    P = [[0] * (n_r + 1) for _ in range(n_o + 1)]
    D[0][0] = 0
    for i in range(n_o + 1):
        Di, Pi = D[i], P[i]
        for j in range(n_r + 1):
            if i == j == 0:
                continue
            best, mv = INF, 0
            if i and j:
                v = D[i - 1][j - 1] + 1 - sim(i - 1, j - 1)
                if v < best: best, mv = v, 1
            if i:
                v = D[i - 1][j] + 0.9
                if v < best: best, mv = v, 2
            if j:
                v = Di[j - 1] + 0.9
                if v < best: best, mv = v, 3
            Di[j], Pi[j] = best, mv
    pairs, i, j = {}, n_o, n_r
    while i or j:
        mv = P[i][j]
        if mv == 1:
            pairs[j - 1] = i - 1; i -= 1; j -= 1
        elif mv == 2:
            i -= 1
        else:
            j -= 1
    return pairs


def main() -> None:
    ours_path, ref_path, *skip = sys.argv[1:]
    ours, o_names = read_gp(ours_path, [])
    import os
    ref, r_names = (read_gpif if ref_path.endswith(".gp") else read_gp)(ref_path, skip)
    scale = float(os.environ.get("REF_SCALE", "1"))  # 2 = reference written half time
    ref = {k: [(pos * scale, p) for pos, p in v] for k, v in ref.items()}
    ref = defaultdict(list, ref)
    print("reference tracks:", r_names)
    pc = lambda p: p % 12
    o_g, r_g = by_beat(ours["guitar"], pc), by_beat(ref["guitar"], pc)
    # Align on guitar + bass + drums pitch classes together.
    allo = by_beat(ours["guitar"] + ours["bass"], pc)
    allr = by_beat(ref["guitar"] + ref["bass"], pc)
    for pos, p in ours["drums"]:
        allo[round(pos * 4) // 4][(round(pos * 4) % 4, 100 + hash(DRUM_KIND.get(p)) % 7)] += 1
    for pos, p in ref["drums"]:
        allr[round(pos * 4) // 4][(round(pos * 4) % 4, 100 + hash(DRUM_KIND.get(p)) % 7)] += 1
    n_o = max(allo) + 1 if allo else 0
    n_r = max(allr) + 1 if allr else 0
    pairs = dtw(allo, allr, n_o, n_r)
    offs = Counter(i - j for j, i in pairs.items())
    print(f"beats: ours {n_o}, reference {n_r}; matched {len(pairs)}; "
          f"common shifts (our beat - ref beat): {offs.most_common(4)}")
    for part, keys in (("guitar", (("exact pitch", lambda p: p), ("note name", pc))),
                       ("bass", (("exact pitch", lambda p: p), ("note name", pc))),
                       ("drums", (("drum kind", lambda p: DRUM_KIND.get(p, "other")),))):
        for label, key in keys:
            o_b, r_b = by_beat(ours[part], key), by_beat(ref[part], key)
            H = sum(match_beats(r_b[j], o_b.get(i, Counter())) for j, i in pairs.items())
            R = sum(sum(c.values()) for c in r_b.values())
            O = sum(sum(c.values()) for c in o_b.values())
            print(f"{part:6} {label:11}: found {H}/{R} ({H / max(R, 1):.0%}), "
                  f"ours {O} ({H / max(O, 1):.0%} right)")
    lead_score(ours_path, ref_path, pairs, scale)
    # drums by kind
    kinds = lambda p: DRUM_KIND.get(p, "other")
    o_b, r_b = by_beat(ours["drums"], kinds), by_beat(ref["drums"], kinds)
    for k in ("kick", "snare", "hihat", "cymbal", "tom"):
        rk = {j: Counter({x: c for x, c in v.items() if x[1] == k}) for j, v in r_b.items()}
        ok = {i: Counter({x: c for x, c in v.items() if x[1] == k}) for i, v in o_b.items()}
        H = sum(match_beats(rk[j], ok.get(i, Counter())) for j, i in pairs.items() if j in rk)
        R = sum(sum(c.values()) for c in rk.values())
        O = sum(sum(c.values()) for c in ok.values())
        print(f"  drums {k:6}: found {H}/{R} ({H / max(R, 1):.0%}), ours {O}")



# ---------------------------------------------------------- lead sorting

LEAD_WORDS = ("lead", "solo")


def guitar_roles(path: str, scale: float = 1.0, use_env: bool = True) -> dict[str, list]:
    """Guitar notes split by role: track names holding "lead"/"solo" are lead.

    Returns:
        {"lead": [(pos, pitch)], "rhythm": [...]}; empty if no track is lead.
    """
    if path.endswith(".gp"):
        r = ET.fromstring(zipfile.ZipFile(path).read("Content/score.gpif"))
        names = [(t.findtext("Name") or "").strip() for t in r.find("Tracks")]
        reader = read_gpif
    else:
        names = [t.name for t in gp.parse(path).tracks]
        reader = read_gp
    import os
    # LEAD="Name 1;Name 2": exact track names that are lead.
    # LEAD_WHILE="Main>Companion": Main is lead only while Companion plays
    # (e.g. Freewill's "Guitar" during "Rhythm Guitar During Solo").
    env = os.environ if use_env else {}   # our own tabs: names only
    lead_names = {n.strip() for n in env.get("LEAD", "").split(";") if n.strip()}
    main, _, companion = env.get("LEAD_WHILE", "").partition(">")
    per = {}
    for k, name in enumerate(names):
        others = ["=" + n for j, n in enumerate(names) if j != k]
        notes, _ = reader(path, others)
        if notes.get("guitar"):
            per[name] = [(p * scale, x) for p, x in notes["guitar"]]
    window = None
    if companion and per.get(companion):
        pos = [p for p, _ in per[companion]]
        window = (min(pos), max(pos) + 4 * scale)
    out = {"lead": [], "rhythm": []}
    for name, notes in per.items():
        if name == main and window:
            for n in notes:
                out["lead" if window[0] <= n[0] < window[1] else "rhythm"].append(n)
            continue
        lead = name != companion and (name in lead_names or (
            not lead_names and any(w in name.lower() for w in LEAD_WORDS)))
        out["lead" if lead else "rhythm"] += notes
    return out


def lead_score(ours_path: str, ref_path: str, pairs: dict, scale: float = 1.0) -> None:
    """Print how well our Lead/Rhythm split matches the reference's.

    Only reference notes unique to one role count (a riff the lead player
    doubles with the rhythm player is not a lead note). A reference note
    counts when one of our notes matches it (same beat via ``pairs``,
    within one 1/16, same note name); then we check our note's track.
    """
    ref = guitar_roles(ref_path, scale)
    if not ref["lead"]:
        print("lead sorting: reference has no lead/solo track")
        return
    ours = guitar_roles(ours_path, use_env=False)
    key = lambda pos, p: (round(pos * 4), p % 12)
    ref_keys = {role: {key(*n) for n in ref[role]} for role in ref}
    only = {"lead": ref_keys["lead"] - ref_keys["rhythm"],
            "rhythm": ref_keys["rhythm"] - ref_keys["lead"]}
    our_role = {}
    for role in ("rhythm", "lead"):
        for n in ours[role]:
            our_role[key(*n)] = role
    o2r = {i: j for j, i in pairs.items()}
    # Our notes, moved to reference beat positions.
    mapped = {}
    for (s, pc), role in our_role.items():
        j = o2r.get(s // 4)
        if j is not None:
            mapped[(j * 4 + s % 4, pc)] = role
    for role in ("lead", "rhythm"):
        got = Counter()
        for s, pc in only[role]:
            hit = next((mapped[(s + d, pc)] for d in (0, -1, 1) if (s + d, pc) in mapped), None)
            if hit:
                got[hit] += 1
        n = sum(got.values())
        print(f"lead sorting: reference {role:6}-only notes {len(only[role]):5}, we found {n:5}; "
              f"of those, in our Lead track {got['lead'] / max(n, 1):.0%}")


if __name__ == "__main__":
    main()
