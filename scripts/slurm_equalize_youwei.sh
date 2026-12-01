#!/usr/bin/env bash
#SBATCH --job-name=youwei-equalize
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --mem=192G
#SBATCH --time=01:00:00
#SBATCH --output=logs/youwei-equalize-%j.out
#SBATCH --error=logs/youwei-equalize-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from repo root}"
: "${CHECKPOINT:?floating cyclic checkpoint}"
: "${ADAFACE_REPO:?author source checkout}"
: "${DATA_ROOT:?training dataset parent}"
: "${OUT:?new calibration output directory}"
: "${PW2_BITS:?}"
: "${DW_BITS:?}"
: "${PW1_BITS:?}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"${PYTHON:-python}" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m youwei_works.search_quant_equalization --checkpoint "$CHECKPOINT" \
    --adaface-repo "$ADAFACE_REPO" --data-root "$DATA_ROOT" --output "$OUT" \
    --pw2-bits "$PW2_BITS" --dw-bits "$DW_BITS" --pw1-bits "$PW1_BITS" \
    --total-bits "${TOTAL_BITS:-32}" --images "${IMAGES:-64}" \
    --max-pw2-gain "${MAX_PW2_GAIN:-8192}" \
    --min-dw-power "${MIN_DW_POWER:--10}" --min-gate-power "${MIN_GATE_POWER:--8}"
