#!/bin/bash
# Phase 8 多種子執行流（單一場景）：5 seeds × (5-arm ablation @600 rounds + dual r=1)
# 用法（於 repo 根目錄）：bash scripts/phase8/run_stream.sh <dataset> <protocol>
# 前置：該場景的 ingestion / graph layer / descriptors 已完成。
# 注意：--seed 需要 model/backends.py 的 seed 修正（2026-08-27）才對 xgboost 生效。
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-python}
mkdir -p logs/phase8
export OMP_NUM_THREADS=${OMP_THREADS:-4}
ds=$1; proto=$2
for s in 42 7 13 21 99; do
  $PY -m model.run_train --dataset "$ds" --protocol "$proto" --arm all \
      --num-rounds 600 --seed $s --out-root data/phase8/seed$s \
      > "logs/phase8/${ds}_${proto}_seed${s}_all.out" 2>&1 \
      || echo "FAIL all $ds $proto seed$s"
  $PY -m model.run_train --dataset "$ds" --protocol "$proto" --arm full \
      --channels dual --lambda-neg-ratio 1 --base-lambda 0.005 \
      --num-rounds 600 --seed $s --out-root data/phase8_dual/seed$s \
      > "logs/phase8/${ds}_${proto}_seed${s}_dual.out" 2>&1 \
      || echo "FAIL dual $ds $proto seed$s"
  echo "seed $s done: $ds $proto"
done
echo "STREAM DONE: $ds $proto"
touch "logs/phase8/DONE_${ds}_${proto}"
