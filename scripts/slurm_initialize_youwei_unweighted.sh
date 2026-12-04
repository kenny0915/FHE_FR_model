#!/usr/bin/env bash
#SBATCH --job-name=youwei-unweighted-init
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --mem=128G
#SBATCH --time=00:20:00
#SBATCH --output=logs/youwei-unweighted-init-%j.out
#SBATCH --error=logs/youwei-unweighted-init-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${CHECKPOINT:?floating teacher checkpoint}"
: "${ADAFACE_REPO:?}"
: "${DATA_ROOT:?}"
: "${OUT:?new initialization directory}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
"${PYTHON:-python}" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m youwei_works.initialize_unweighted --checkpoint "$CHECKPOINT" \
    --adaface-repo "$ADAFACE_REPO" --data-root "$DATA_ROOT" --output "$OUT" \
    --images "${IMAGES:-256}" --ridge "${RIDGE:-0.01}"
