#!/usr/bin/env bash
# Run every fidelity check on every reference song.
# Usage (from the project root): bash tools/run_refs.sh > out/refs_report.txt
# Needs out/<song>/<song>.gp5, out/<song>/stems/..., and out/_raw/<song>/midi/guitar.mid.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
M=/mnt/g/iTunes/Music

# name | recording | tab | skip args | env settings
SONGS=(
  "05 Fly by Night|$M/Rush/Fly By Night/05 Fly by Night.mp3|/home/drj/gps/rush/fly_by_night.gp3||"
  "01 Hells Bells|$M/AC_DC/Back In Black/01 Hells Bells.mp3|/home/drj/gps/Standard/AC_DC-Hells Bells-07-10-2026.gp|Vocals|"
  "Higher|$M/Creed/Human Clay/Higher.mp3|/home/drj/gps/DropD/Creed-Higher-07-06-2026.gp|Vocals|REF_SCALE=2"
  "02 Freewill|$M/Rush/Permanent Waves/02 Freewill.mp3|/home/drj/gps/rush/freewill_2.gp4||LEAD_WHILE=Guitar>Rhythm Guitar During Solo"
  "04 Limelight|$M/Rush/Moving Pictures/04 Limelight.mp3|/home/drj/gps/rush/limelight.gp4||LEAD=Alex Lifeson - Solo"
  "03 Red Sector 'A'|$M/Rush/Grace Under Pressure/03 Red Sector 'A'.mp3|/home/drj/gps/rush/red_sector_a.gp3|=Geddy|"
  "08 The Ocean|$M/Led Zeppelin/Houses Of The Holy/08 The Ocean.mp3|/home/drj/gps/lz/the_ocean_3.gp4|Vocals|LEAD=Guitar 2;Guitar 3"
  "2-06 The Wanton Song|$M/Led Zeppelin/Physical Graffiti/2-06 The Wanton Song.mp3|/home/drj/gps/lz/the_wanton_song.gp3||LEAD=Guitar 1"
  "16 La Grange|$M/Compilations/Greatest Hits/16 La Grange.m4a|/home/drj/gps/Standard/ZZ-TOP_la_grange_4.gp5||LEAD=Dist. Guitar 2"
)

for row in "${SONGS[@]}"; do
  IFS='|' read -r name rec tab skip envs <<< "$row"
  echo "################ $name"
  envargs=()
  [ -n "$envs" ] && envargs=("$envs")
  skipargs=()
  [ -n "$skip" ] && skipargs=("$skip")
  env "${envargs[@]}" $PY tools/compare_beats.py "out/$name/$name.gp5" "$tab" "${skipargs[@]}" 2>&1 | grep -v -i warn
  $PY - "out/_raw/$name/midi/guitar.mid" <<'EOF'
import sys, pretty_midi
from collections import Counter
ps = [n.pitch for i in pretty_midi.PrettyMIDI(sys.argv[1]).instruments for n in i.notes]
c = Counter(ps)
print(f"tuning check: raw guitar D2 {c[38]}/{len(ps)} ({c[38] / max(len(ps), 1):.1%}), E2 {c[40]}")
EOF
  grep -h "tuning:" "out/ref_run_$name.log" 2>/dev/null | tail -1
  env "${envargs[@]}" $PY tools/bar_probe.py "$rec" "out/$name/stems/htdemucs_6s/guitar.wav" \
      "out/_raw/$name/midi/guitar.mid" "out/$name/$name.gp5" "$tab" "${skipargs[@]}" 2>&1 \
      | grep -E "deviation|narrow|cut 1.5"
done
