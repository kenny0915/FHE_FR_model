#!/usr/bin/env bash
#SBATCH --job-name=youwei-dyadic-metric
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --mem=192G
#SBATCH --time=00:15:00
#SBATCH --output=logs/youwei-dyadic-metric-%j.out
#SBATCH --error=logs/youwei-dyadic-metric-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${CHECKPOINT:?dyadic QAT checkpoint}"
: "${ALIGNMENT_CACHE:?MS1M training embeddings for this checkpoint}"
: "${PARENT_TARGET:?full source IJB-C target report}"
: "${ADAFACE_REPO:?}"
: "${DATA_ROOT:?}"
: "${OUT:?new output}"
: "${IJBC_ROOT:?}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
"${PYTHON:-python}" -m youwei_works.calibrate_dyadic_metric --checkpoint "$CHECKPOINT" \
    --alignment-cache "$ALIGNMENT_CACHE" --data-root "$DATA_ROOT" --adaface-repo "$ADAFACE_REPO" \
    --output "$OUT" --skip-if-target "$PARENT_TARGET"
if [[ ! -f "$OUT/student_metric.pt" ]]; then
    echo 'No new metric selected; source checkpoint remains the reference.'
    exit 0
fi
export CHECKPOINT="$OUT/student_metric.pt" IJBC_OUT="${OUT}_ijbc" FLOAT_RECOVERY=0
bash scripts/slurm_verify_weighted_sum_youwei.sh
