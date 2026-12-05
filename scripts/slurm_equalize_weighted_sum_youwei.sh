#!/usr/bin/env bash
#SBATCH --job-name=youwei-mt-equalize
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --mem=128G
#SBATCH --time=00:15:00
#SBATCH --output=logs/youwei-mt-equalize-%j.out
#SBATCH --error=logs/youwei-mt-equalize-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${CHECKPOINT:?verified QAT teacher}"
: "${ADAFACE_REPO:?}"
: "${DATA_ROOT:?}"
: "${OUT:?new output directory}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
read -r -a product_powers <<< "${PRODUCT_POWERS:-0}"
"${PYTHON:-python}" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m youwei_works.search_weighted_sum_equalization --checkpoint "$CHECKPOINT" \
    --adaface-repo "$ADAFACE_REPO" --data-root "$DATA_ROOT" --output "$OUT" \
    --images "${IMAGES:-64}" --max-power "${MAX_POWER:-12}" \
    --product-powers "${product_powers[@]}"
