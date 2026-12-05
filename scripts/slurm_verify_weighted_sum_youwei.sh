#!/usr/bin/env bash
#SBATCH --job-name=youwei-mt-verify
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --mem=192G
#SBATCH --time=00:20:00
#SBATCH --output=logs/youwei-mt-verify-%j.out
#SBATCH --error=logs/youwei-mt-verify-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from repo root}"
: "${CHECKPOINT:?completed QAT checkpoint}"
: "${OUT:?model output directory}"
: "${IJBC_ROOT:?official IJBC directory}"
PYTHON="${PYTHON:-python}"
IJBC_OUT="${IJBC_OUT:-${OUT}_ijbc}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
target_extra=()
if [[ "${FLOAT_RECOVERY:-0}" == 1 ]]; then
    target_extra+=(--floating-recovery)
else
"$PYTHON" -m youwei_works.export_ckks --checkpoint "$CHECKPOINT" --device cuda \
    --output "$OUT/coefficients_cuda.pt"
"$PYTHON" -m youwei_works.verify_integer_export --checkpoint "$CHECKPOINT" \
    --coefficients "$OUT/coefficients_cuda.pt" --output "$OUT/integer_verification.json"
fi
"$PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m youwei_works.evaluate_ijbc --checkpoint "$CHECKPOINT" --mode cyclic --qat saved \
    --data "$IJBC_ROOT" --output "$IJBC_OUT" --batch-size 64 --workers 8
"$PYTHON" -m youwei_works.ijbc_target --report "$IJBC_OUT/report.json" \
    --weight-scale-bits 28 --output "$IJBC_OUT/target_96.json" "${target_extra[@]}"
