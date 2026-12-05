#!/usr/bin/env bash
#SBATCH --job-name=youwei-state-gauge
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --mem=96G
#SBATCH --time=00:10:00
#SBATCH --output=logs/youwei-state-gauge-%j.out
#SBATCH --error=logs/youwei-state-gauge-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${SOURCE:?weighted cyclic checkpoint}"
: "${ADAFACE_REPO:?}"
: "${DATA_ROOT:?}"
: "${OUT:?new output}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
"${PYTHON:-python}" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m youwei_works.initialize_state_gauge --source "$SOURCE" --adaface-repo "$ADAFACE_REPO" \
    --data-root "$DATA_ROOT" --output "$OUT" --skip-bits "${SKIP_BITS:-3}" \
    --minimum-gain "${MIN_GAIN:-0.015625}" --maximum-gain "${MAX_GAIN:-64}"
