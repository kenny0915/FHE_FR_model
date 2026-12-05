#!/usr/bin/env bash
#SBATCH --job-name=youwei-dyadic-init
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --mem=128G
#SBATCH --time=00:05:00
#SBATCH --output=logs/youwei-dyadic-init-%j.out
#SBATCH --error=logs/youwei-dyadic-init-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${SOURCE:?verified folded teacher}"
: "${ADAFACE_REPO:?}"
: "${DATA_ROOT:?}"
: "${OUT:?new initialization output}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
"${PYTHON:-python}" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m youwei_works.initialize_dyadic_skip --source "$SOURCE" --adaface-repo "$ADAFACE_REPO" \
    --data-root "$DATA_ROOT" --output "$OUT" --skip-bits "${SKIP_BITS:-4}" --images "${IMAGES:-64}"
