#!/usr/bin/env bash
#SBATCH --job-name=youwei-rebase
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/youwei-rebase-%j.out
#SBATCH --error=logs/youwei-rebase-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from repo root}"
: "${CHECKPOINT:?QAT source checkpoint}"
: "${ADAFACE_REPO:?author source checkout}"
: "${DATA_ROOT:?training dataset parent}"
: "${OUT:?new output directory}"
: "${PW2_BITS:?}"
: "${DW_BITS:?}"
: "${PW1_BITS:?}"
: "${TOTAL_BITS:?}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python}"
"$PYTHON" -m youwei_works.rebase_qat_budget --device cuda --checkpoint "$CHECKPOINT" \
    --output "$OUT" --adaface-repo "$ADAFACE_REPO" --data-root "$DATA_ROOT" \
    --pw2-bits "$PW2_BITS" --dw-bits "$DW_BITS" --pw1-bits "$PW1_BITS" --total-bits "$TOTAL_BITS"
"$PYTHON" -m youwei_works.export_ckks --device cuda --checkpoint "$OUT/student_final.pt" \
    --output "$OUT/coefficients_cuda.pt"
"$PYTHON" -m youwei_works.verify_integer_export --checkpoint "$OUT/student_final.pt" \
    --coefficients "$OUT/coefficients_cuda.pt" --output "$OUT/integer_export_cuda_check.json"
