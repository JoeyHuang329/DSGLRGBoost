#!/bin/bash
# DGraph-Fin 全自動管線：ingestion(both) → graph layer(oot) → descriptors → 3 arms × 5 seeds
# 用法（於 repo 根目錄）：bash scripts/phase8/run_dgf.sh
# seed-major：先湊齊同 seed 的 vanilla/wo_laplacian/full 三元組，配對檢定才有用。
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-python}
mkdir -p logs/phase8
export OMP_NUM_THREADS=${OMP_THREADS:-8}

echo "DGF: ingestion start"
$PY -m data.run_ingestion --dataset dgraphfin --split-protocol both \
    > logs/phase8/ingest_dgraphfin.out 2>&1 || { echo "DGF FAIL ingestion"; exit 1; }
echo "DGF: ingestion done"

$PY -m graph.run_graph_layer --dataset dgraphfin --protocol oot --build-unsigned-control \
    > logs/phase8/graph_dgraphfin_oot.out 2>&1 || { echo "DGF FAIL graph_layer"; exit 1; }
echo "DGF: graph layer done"

$PY -m graph.run_descriptors --dataset dgraphfin --protocol oot \
    > logs/phase8/desc_dgraphfin_oot.out 2>&1 || { echo "DGF FAIL descriptors"; exit 1; }
echo "DGF: descriptors done"

for s in 42 7 13 21 99; do
  for arm in vanilla wo_laplacian full; do
    $PY -m model.run_train --dataset dgraphfin --protocol oot --arm $arm \
        --seed $s --out-root data/phase8_dgf/$arm/seed$s \
        > "logs/phase8/dgf_oot_seed${s}_${arm}.out" 2>&1 \
        || echo "DGF FAIL train $arm seed$s"
  done
  echo "DGF seed $s done (3 arms)"
done
echo "DGF STREAM DONE"
touch logs/phase8/DONE_dgraphfin_oot
