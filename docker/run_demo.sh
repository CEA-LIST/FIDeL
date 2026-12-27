#!/bin/bash
# Scores the released data and prints AUROC and best F1 next to Table I of the paper.
# DATA (default /work/data): soldering_2 is downloaded there if it is missing (0.9 GB);
# BotFails is scored too if DATA/BotFails exists (BOTFAILS=1 downloads it, 5 GB).
set -e
DATA=${DATA:-/work/data}
OUT=${OUT:-/work/out}
HERE=/opt/FIDeL/docker
export PYTHONPATH=/opt/FIDeL/src:$PYTHONPATH
if python -c "import sys, torch; sys.exit(not torch.cuda.is_available())"; then ENCODERS="resnet18 dinoV2"; else ENCODERS="resnet18"; fi
mkdir -p "$DATA" "$OUT"
if [ ! -d "$DATA/soldering_2_expert" ]; then
  gdown --continue 1XPgYZVfaYmQ1UjWWLLsdXj6I09h219gq -O "$DATA/data.zip"
  unzip -q "$DATA/data.zip" -d "$DATA/unzip"
  mv "$DATA"/unzip/data/soldering_2_* "$DATA/"
fi
if [ -n "$BOTFAILS" ]; then python $HERE/get_botfails.py "$DATA"; fi

score() { # task expert test camera
  [ -f "$OUT/$1.npz" ] || python $HERE/fast_eval.py --expert "$2" --test "$3" --camera "$4" --encoders $ENCODERS --out "$OUT/$1.npz"
}
score soldering_2 "$DATA/soldering_2_expert" "$DATA/soldering_2_anomaly" logitech_1
if [ -d "$DATA/BotFails/test" ]; then
  for dir in "$DATA"/BotFails/test/*_anomaly; do
    task=$(basename "$dir" _anomaly)
    case $task in industrial_robothon*|industrial_screws*) cam=logitech_2 ;; *) cam=logitech_1 ;; esac
    score "$task" "$DATA/BotFails/normal_train/${task}_expert" "$dir" $cam
  done
fi
python $HERE/score_table.py --scores "$OUT" --labels /opt/FIDeL/Labels
