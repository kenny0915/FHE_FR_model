#!/usr/bin/env bash
#SBATCH --job-name=youwei-block-dyadic
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --mem=192G
#SBATCH --time=01:15:00
#SBATCH --output=logs/youwei-block-dyadic-%j.out
#SBATCH --error=logs/youwei-block-dyadic-%j.err
set -euo pipefail
if [[ "${SMOKE_UPDATES:-0}" != 0 ]]; then
    echo 'Formal recovery/QAT requires the complete schedule; run integration smoke via the progressive wrapper.' >&2
    exit 2
fi
cd "${SLURM_SUBMIT_DIR:?}"
: "${TEACHER:?verified folded QAT teacher}"
: "${INIT:?initialized or recovered block-dyadic student}"
: "${OUT:?new stage output}"
: "${IJBC_ROOT:?official IJBC root}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export DYADIC_SKIP=1 WEIGHTED_SUM_DW=0
export STAGE="${STAGE:-cyclic}" WEIGHTED_SUM_SKIP_BITS="${SKIP_BITS:-4}"
if [[ "$STAGE" != cyclic && "$STAGE" != qat ]]; then
    echo 'STAGE must be cyclic or qat' >&2
    exit 2
fi
export NO_EARLY_STOP=1 SCREEN_STUDENT_BATCHES=1 COORDINATE_GRAD_CLIP=1 SKIP_UNSAFE_GRADIENTS=1
export TRAIN_HEAD="${TRAIN_HEAD:-1}" FEATURE_WEIGHT="${FEATURE_WEIGHT:-0.5}"
export EMBEDDING_WEIGHT=1 NMSE_WEIGHT=0.1
export WEIGHTED_SUM_EXTRA_BITS=0 WEIGHTED_SUM_WARM_STEPS=0 WEIGHTED_SUM_RESCALE_PROXY=0
if [[ "$STAGE" == cyclic ]]; then
    export STEPS="${STEPS:-6000}" LOCAL_STEPS="${LOCAL_STEPS:-1000}" RAMP_STEPS="${RAMP_STEPS:-3000}"
    export SKIP_TRANSITION_STEPS="${SKIP_TRANSITION_STEPS:-1000}" SKIP_ANCHOR="${SKIP_ANCHOR:-$TEACHER}"
    export LR="${LR:-0.00002}" SEED="${SEED:-80}"
else
    : "${ENCODER_EVIDENCE:?Lattigo conformance including deployment skip/DW scales}"
    # Explicit conversion changes the scalar denominator while preserving the
    # recovered inference scalars whenever the target grid is finer. Search
    # changes only equivalent existing DW/PW parameters, not the model graph.
    if [[ "${CALIBRATE:-1}" == 1 ]]; then
    "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc-per-node=8 \
        -m youwei_works.search_weighted_sum_equalization --checkpoint "$TEACHER" --init "$INIT" \
        --skip-bits "$WEIGHTED_SUM_SKIP_BITS" --adaface-repo "$ADAFACE_REPO" \
        --data-root "$DATA_ROOT" --output "${OUT}_calibration" --images 64 --max-power 12 \
        --product-powers -4 -3 -2 -1 0 1 2 3 4
    export INIT="${OUT}_calibration/student_equalized.pt"
    fi
    export STEPS="${STEPS:-5000}" LOCAL_STEPS="${LOCAL_STEPS:-1000}" RAMP_STEPS="${RAMP_STEPS:-2000}"
    export SKIP_TRANSITION_STEPS=0 LR="${LR:-0.00001}" SEED="${SEED:-81}"
fi
export EVAL_EVERY="${EVAL_EVERY:-1000}"
training_exit=0
# Calibration uses the saved folded-QAT teacher; distillation can instead use
# the original floating teacher already supported by the progressive trainer.
TEACHER="${DISTILL_TEACHER:-$TEACHER}" bash scripts/slurm_progressive_youwei_recovery.sh || training_exit=$?
if [[ ! -f "$OUT/student_final.pt" ]]; then
    echo "No saved checkpoint available for evaluation; training exit=$training_exit" >&2
    if [[ "$training_exit" == 0 ]]; then training_exit=1; fi
    exit "$training_exit"
fi
export CHECKPOINT="$OUT/student_final.pt" IJBC_OUT="${OUT}_ijbc"
if [[ "$STAGE" == cyclic ]]; then
    export FLOAT_RECOVERY=1
else
    export FLOAT_RECOVERY=0
fi
bash scripts/slurm_verify_weighted_sum_youwei.sh
exit "$training_exit"
