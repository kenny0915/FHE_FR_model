#!/usr/bin/env bash
#SBATCH --job-name=youwei-direct-skip
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --mem=192G
#SBATCH --time=01:00:00
#SBATCH --output=logs/youwei-direct-skip-%j.out
#SBATCH --error=logs/youwei-direct-skip-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${SOURCE:?weighted floating cyclic checkpoint}"
: "${RUN_ROOT:?new experiment root}"
: "${ADAFACE_REPO:?}"
: "${DATA_ROOT:?}"
: "${VAL_ROOT:?}"
: "${REFERENCE:?}"
: "${ENCODER_EVIDENCE:?}"
export PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TEACHER="$SOURCE" INIT="$SOURCE" OUT="$RUN_ROOT/float" STAGE=cyclic
export UNWEIGHTED_SKIP=1 FOLDED_MASKS=0 TRAIN_HEAD=1 SCREEN_STUDENT_BATCHES=1 NO_EARLY_STOP=1
export STEPS="${FLOAT_STEPS:-20000}" LOCAL_STEPS=0 RAMP_STEPS=1 INITIAL_MIX=1
export SKIP_TRANSITION_STEPS="${TRANSITION_STEPS:-12000}" SKIP_ANCHOR="$SOURCE"
export LR="${FLOAT_LR:-0.0001}" FEATURE_WEIGHT=0.1 EMBEDDING_WEIGHT=1 NMSE_WEIGHT=0.1
export EVAL_EVERY="${FLOAT_EVAL_EVERY:-4000}" SEED=67
bash scripts/slurm_progressive_youwei_recovery.sh

export CHECKPOINT="$RUN_ROOT/float/student_final.pt" OUT="$RUN_ROOT/float_ijbc"
bash scripts/slurm_eval_youwei_ijbc.sh
if "$PYTHON" -m youwei_works.ijbc_target --report "$OUT/report.json" \
    --output "$OUT/float_target96.json" --floating-recovery --require-unweighted-skip --require-pass; then
    :
else
    gate_status=$?
    if [[ "$gate_status" == 3 ]]; then
        # Preserve the failed FP assessment. Do not mask an architecture recovery
        # failure by proceeding to QAT or substituting a weighted checkpoint.
        exit 0
    fi
    exit "$gate_status"
fi

"$PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m youwei_works.search_quant_equalization --checkpoint "$CHECKPOINT" \
    --adaface-repo "$ADAFACE_REPO" --data-root "$DATA_ROOT" --output "$RUN_ROOT/equalization" \
    --pw2-bits 2 --dw-bits 20 --pw1-bits 6 --total-bits 28 --images 64 \
    --max-pw2-gain 8192 --min-dw-power -10 --min-gate-power -8
export TEACHER="$CHECKPOINT" INIT="$RUN_ROOT/equalization/student_equalized.pt"
export OUT="$RUN_ROOT/qat" STAGE=qat STEPS="${QAT_STEPS:-2000}"
export SKIP_TRANSITION_STEPS=0 TRAIN_HEAD=0 COORDINATE_GRAD_CLIP=1
export LR="${QAT_LR:-0.000002}" FEATURE_WEIGHT=0.25 EVAL_EVERY=1000 SEED=68
bash scripts/slurm_progressive_youwei_recovery.sh
export CHECKPOINT="$OUT/student_final.pt" OUT="$RUN_ROOT/qat_ijbc"
bash scripts/slurm_eval_youwei_ijbc.sh
"$PYTHON" -m youwei_works.export_ckks --device cuda --checkpoint "$CHECKPOINT" \
    --output "$RUN_ROOT/qat/coefficients_cuda.pt"
"$PYTHON" -m youwei_works.verify_integer_export --checkpoint "$CHECKPOINT" \
    --coefficients "$RUN_ROOT/qat/coefficients_cuda.pt" --output "$RUN_ROOT/qat/integer_export_cuda_check.json"
