#!/usr/bin/env bash
#SBATCH --job-name=youwei-dyadic-head
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --mem=192G
#SBATCH --time=00:12:00
#SBATCH --output=logs/youwei-dyadic-head-%j.out
#SBATCH --error=logs/youwei-dyadic-head-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${CHECKPOINT:?dyadic QAT checkpoint}"
: "${TEACHER:?original floating or verified cyclic QAT teacher}"
: "${ADAFACE_REPO:?}"
: "${DATA_ROOT:?}"
: "${OUT:?new alignment output}"
: "${IJBC_ROOT:?}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
extra=()
if [[ -n "${PARENT_TARGET:-}" ]]; then
    extra+=(--skip-if-target "$PARENT_TARGET")
fi
"${PYTHON:-python}" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m youwei_works.calibrate_dyadic_head --checkpoint "$CHECKPOINT" --teacher "$TEACHER" \
    --adaface-repo "$ADAFACE_REPO" --data-root "$DATA_ROOT" --output "$OUT" \
    --fit-images "${FIT_IMAGES:-32768}" --holdout-images "${HOLDOUT_IMAGES:-8192}" \
    "${extra[@]}"
if [[ ! -f "$OUT/student_aligned.pt" ]]; then
    echo 'No new head selected; source checkpoint remains the reference.'
    exit 0
fi
export CHECKPOINT="$OUT/student_aligned.pt" IJBC_OUT="${OUT}_ijbc" FLOAT_RECOVERY=0
bash scripts/slurm_verify_weighted_sum_youwei.sh
