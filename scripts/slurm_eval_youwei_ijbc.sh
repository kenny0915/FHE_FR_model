#!/usr/bin/env bash
#SBATCH --job-name=youwei-ijbc
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --output=logs/youwei-ijbc-%j.out
#SBATCH --error=logs/youwei-ijbc-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
PYTHON_BIN="${PYTHON:-$HOME/.conda/envs/face_recog/bin/python}"
: "${CHECKPOINT:?}"
: "${OUT:?}"
"$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m youwei_works.evaluate_ijbc --checkpoint "$CHECKPOINT" \
  --data "${IJBC_ROOT:-$PWD/ijb/IJBC}" --output "$OUT" \
  --mode "${MODE:-cyclic}" --qat "${QAT:-saved}" \
  --batch-size "${BATCH:-64}" --workers "${WORKERS:-8}"
