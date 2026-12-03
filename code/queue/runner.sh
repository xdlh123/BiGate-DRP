#!/bin/bash
GPU=$1
LIST=$2
cd /path/to/project/pre_train
while IFS='|' read -r name args; do
  [ -z "$name" ] && continue
  run="fix400_$name"
  if [ -f "runs/$run/results.json" ]; then
    n=$(python3 -c "import json;print(len(json.load(open('runs/$run/results.json')).get('history',[])))" 2>/dev/null)
    if [ "$n" = "400" ]; then
      echo "[$(date '+%F %T')] SKIP $run (400 epochs done)"
      continue
    fi
  fi
  echo "[$(date '+%F %T')] START $run on GPU$GPU"
  CUDA_VISIBLE_DEVICES=$GPU python3 -u scripts/train.py \
    --run_name "$run" --split-mode shared_random --epochs 400 \
    --set early_stopping_patience=10000 $args > "logs/$run.log" 2>&1
  echo "[$(date '+%F %T')] DONE $run rc=$?"
done < "$LIST"
echo "[$(date '+%F %T')] QUEUE FINISHED $LIST"
