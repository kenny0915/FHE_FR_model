#!/usr/bin/env bash
#SBATCH --job-name=youwei-cyclic
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --time=04:00:00
#SBATCH --output=logs/youwei-cyclic-%j.out
#SBATCH --error=logs/youwei-cyclic-%j.err
# Submit from the FHE_FR_model repo root, after mkdir -p logs.
# Supply your Slurm account with sbatch -A <account>. No account is assumed.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
: "${ADAFACE_REPO:?path to the author adaface-nano4 checkout}"
: "${DATA_ROOT:?parent directory of the RecordIO dataset}"
: "${TEACHER:?path to original student_final.pt}"
: "${OUT:?new, separate output directory}"
STAGE="${STAGE:-cyclic}"
INIT="${INIT:-$TEACHER}"
GPUS="${GPUS:-8}"
PYTHON="${PYTHON:-python}"
EXTRA=()
if [[ -n "${RESUME:-}" ]]; then
    EXTRA+=(--resume "$RESUME")
fi
[[ -f "$INIT" && -f "$TEACHER" ]] || { echo 'Missing checkpoint'; exit 1; }
[[ -d "$ADAFACE_REPO/distill" && -d "$DATA_ROOT/${DATASET:-ms1m-retinaface-t1}" ]] || {
    echo 'Missing author repo or dataset'; exit 1;
}
if [[ -e "$OUT/student_final.pt" && -z "${RESUME:-}" ]]; then
    echo 'Output already contains a checkpoint; choose a new OUT or supply RESUME'; exit 1
fi
export OMP_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
"$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$GPUS" \
    -m youwei_works.train_cyclic_qat --init "$INIT" --teacher "$TEACHER" \
    --stage "$STAGE" --output "$OUT" --adaface-repo "$ADAFACE_REPO" \
    --data-root "$DATA_ROOT" --dataset "${DATASET:-ms1m-retinaface-t1}" \
    --crop-prob "${CROP_PROB:-0}" \
    --epochs "${EPOCHS:-2}" --batch-size "${BATCH:-32}" --workers "${WORKERS:-8}" \
    --steps-per-epoch "${STEPS_PER_EPOCH:-0}" \
    --bn-calibration-images "${BN_CALIBRATION_IMAGES:-0}" \
    --initial-gate-scale "${INITIAL_GATE_SCALE:-1}" --log-every "${LOG_EVERY:-20}" \
    --lr "${LR:-0.0001}" --pw2-bits "${PW2_BITS:-11}" --dw-bits "${DW_BITS:-11}" \
    --total-bits "${TOTAL_BITS:-32}" \
    --pw1-bits "${PW1_BITS:-10}" --device cuda "${EXTRA[@]}"
