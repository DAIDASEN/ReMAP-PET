#!/usr/bin/env bash
set -euo pipefail
cd /data/Albus/Brain
PY=/data/Albus/miniconda3/bin/python
mkdir -p runs/clinical logs
TRAIN=data/metadata/splits/train_clinical_server.csv
VAL=data/metadata/splits/val_clinical_server.csv
TEST=data/metadata/splits/test_clinical_server.csv
run_probe() {
  local gpu="$1"
  local name="$2"
  local ckpt="$3"
  local log="logs/clinical_${name}.log"
  local out="runs/clinical/${name}_clinical_probe.csv"
  echo "[$(date '+%F %T')] start ${name} gpu=${gpu} ckpt=${ckpt}" | tee "${log}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" scripts/evaluate_pet_clinical_probe.py \
    --checkpoint "${ckpt}" \
    --train "${TRAIN}" \
    --val "${VAL}" \
    --test "${TEST}" \
    --batch-size 4 \
    --num-workers 2 \
    --out "${out}" >> "${log}" 2>&1
  echo "[$(date '+%F %T')] done ${name}" >> "${log}"
}
(
  run_probe 0 remap_pet runs/foundation/medicalnet_layer4_regalign_best.pt
  run_probe 0 medicalnet_frozen runs/foundation/medicalnet_frozen_mlp.pt
  run_probe 0 brainiac_frozen runs/foundation/brainiac_frozen_mlp.pt
) > logs/clinical_queue_gpu0.log 2>&1 &
echo $! > logs/clinical_queue_gpu0.pid
(
  run_probe 1 brainfm_frozen runs/foundation/brainfm_frozen_mlp_b4_best.pt
  run_probe 1 sam_med3d_frozen runs/foundation/sam_med3d_frozen_mlp_best.pt
  run_probe 1 swinunetr_frozen runs/foundation/swinunetr_frozen_mlp_best.pt
) > logs/clinical_queue_gpu1.log 2>&1 &
echo $! > logs/clinical_queue_gpu1.pid
jobs -l

