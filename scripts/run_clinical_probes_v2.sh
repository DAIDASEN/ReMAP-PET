#!/usr/bin/env bash
set -euo pipefail
cd /data/Albus/Brain
PY=/data/Albus/miniconda3/bin/python
mkdir -p runs/clinical logs

# Run SUVR baseline first (no GPU needed)
echo '[2026-05-20 23:18:18] start suvr_baseline' | tee logs/clinical_suvr_baseline.log
 scripts/evaluate_suvr_clinical_probe.py   --train data/metadata/splits/train_clinical_server.csv   --val data/metadata/splits/val_clinical_server.csv   --test data/metadata/splits/test_clinical_server.csv   --out runs/clinical/suvr_clinical_probe.csv >> logs/clinical_suvr_baseline.log 2>&1
echo '[2026-05-20 23:18:18] done suvr_baseline' >> logs/clinical_suvr_baseline.log

TRAIN=data/metadata/splits/train_clinical_server.csv
VAL=data/metadata/splits/val_clinical_server.csv
TEST=data/metadata/splits/test_clinical_server.csv

run_probe() {
  local gpu=""
  local name=""
  local ckpt=""
  local log="logs/clinical_winget.log"
  local out="runs/clinical/winget_clinical_probe.csv"
  echo "[2026-05-20 23:18:18] start winget gpu= ckpt=" | tee ""
  CUDA_VISIBLE_DEVICES="" "" scripts/evaluate_pet_clinical_probe.py     --checkpoint ""     --train ""     --val ""     --test ""     --batch-size 4     --num-workers 2     --out "" >> "" 2>&1
  echo "[2026-05-20 23:18:19] done winget" >> ""
}

(
  run_probe 0 remap_pet runs/foundation/medicalnet_layer4_regalign_best.pt
  run_probe 0 medicalnet_frozen runs/foundation/medicalnet_frozen_mlp.pt
  run_probe 0 brainiac_frozen runs/foundation/brainiac_frozen_mlp.pt
) > logs/clinical_queue_gpu0.log 2>&1 &
echo  > logs/clinical_queue_gpu0.pid

(
  run_probe 1 brainfm_frozen runs/foundation/brainfm_frozen_mlp_b4_best.pt
  run_probe 1 sam_med3d_frozen runs/foundation/sam_med3d_frozen_mlp_best.pt
  run_probe 1 swinunetr_frozen runs/foundation/swinunetr_frozen_mlp_best.pt
) > logs/clinical_queue_gpu1.log 2>&1 &
echo  > logs/clinical_queue_gpu1.pid

jobs -l

