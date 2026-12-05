#!/usr/bin/env bash
#SBATCH --job-name=youwei-prototypes
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:8
#SBATCH --mem=64G
#SBATCH --time=00:08:00
#SBATCH --output=logs/youwei-prototypes-%j.out
#SBATCH --error=logs/youwei-prototypes-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${CACHE:?original-teacher MS1M embedding cache}"
: "${TEACHER:?matching original floating teacher}"
: "${DATA_ROOT:?}"
: "${OUT:?new output}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
"${PYTHON:-python}" -m youwei_works.identity_prototypes --cache "$CACHE" \
    --labels "$DATA_ROOT/ms1m-retinaface-t1/record_index_cache.npz" \
    --teacher "$TEACHER" --output "$OUT"
