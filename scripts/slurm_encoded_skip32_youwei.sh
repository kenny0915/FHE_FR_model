#!/usr/bin/env bash
#SBATCH --job-name=youwei-encoded32
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --mem=192G
#SBATCH --time=01:30:00
#SBATCH --output=logs/youwei-encoded32-%j.out
#SBATCH --error=logs/youwei-encoded32-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${SOURCE:?original verified32-bit cyclic QAT model}"
: "${OUT:?new output prefix}"
: "${ENCODER_EVIDENCE:?Lattigo checks of all deployment scales}"
: "${IJBC_ROOT:?}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python}"
if [[ "${FOLDED_DW:-0}" == 1 ]]; then
    : "${PARENT:?completed single-DW training output}"
    need=$("$PYTHON" - "$PARENT" <<'PY'
import json,sys
from pathlib import Path
from youwei_works.audit_encoded_skip import fallback_needed
p=Path(sys.argv[1]);r=json.loads(Path(str(p)+'_ijbc/report.json').read_text());t=json.loads(Path(str(p)+'_ijbc/target_96.json').read_text())
print(int(fallback_needed(r,t,p/'student_final.pt')))
PY
)
    if [[ "$need" == 0 ]]; then
        echo 'Single-DW QAT passes target; folded-DW fallback skipped.'
        exit 0
    fi
fi
extra=()
if [[ "${FOLDED_DW:-0}" == 1 ]]; then extra+=(--folded-dw); fi
"$PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m youwei_works.calibrate_encoded_skip --checkpoint "$SOURCE" --adaface-repo "$ADAFACE_REPO" \
    --data-root "$DATA_ROOT" --output "${OUT}_calibration" --skip-bits "${SKIP_BITS:-8}" "${extra[@]}"
export INIT="${OUT}_calibration/student_initialized.pt" STAGE=qat
# Keep the native32-bit student's vector skip parameters; do not invoke any
# legacy28-bit conversion or its SAM4 message-scale proxy.
export DYADIC_SKIP=0 WEIGHTED_SUM_DW=0 UNWEIGHTED_SKIP=0 FOLDED_MASKS=0
export TRAIN_HEAD=0 NO_EARLY_STOP=1 SCREEN_STUDENT_BATCHES=1 COORDINATE_GRAD_CLIP=1 SKIP_UNSAFE_GRADIENTS=1
export SKIP_TRANSITION_STEPS=0 INITIAL_MIX=1 LOCAL_STEPS=0 RAMP_STEPS=1
export STEPS="${STEPS:-5000}" LR="${LR:-0.000005}" FEATURE_WEIGHT=.25 EMBEDDING_WEIGHT=1 NMSE_WEIGHT=.1
export SEED="${SEED:-96}" LOWRES_PROB=0 PHOTO_PROB=0 IDENTITY_PROTOTYPES="" PROTOTYPE_WEIGHT=0 EVAL_INIT=0
stage_out="$OUT"
OUT="${stage_out}_smoke" SMOKE_UPDATES=2 EVAL_EVERY=2 bash scripts/slurm_progressive_youwei_recovery.sh
"$PYTHON" -m youwei_works.audit_encoded_skip --init "$INIT" --smoke "${stage_out}_smoke"
export OUT="$stage_out" SMOKE_UPDATES=0 EVAL_EVERY=1000
bash scripts/slurm_progressive_youwei_recovery.sh
export CHECKPOINT="$OUT/student_final.pt" IJBC_OUT="${OUT}_ijbc" FLOAT_RECOVERY=0
# This verifier is format-dispatched and includes the three bias payloads.
"$PYTHON" -m youwei_works.export_ckks --checkpoint "$CHECKPOINT" --device cuda --output "$OUT/coefficients_cuda.pt"
"$PYTHON" -m youwei_works.verify_integer_export --checkpoint "$CHECKPOINT" --coefficients "$OUT/coefficients_cuda.pt" --output "$OUT/integer_verification.json"
"$PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 -m youwei_works.evaluate_ijbc \
    --checkpoint "$CHECKPOINT" --mode cyclic --qat saved --data "$IJBC_ROOT" --output "$IJBC_OUT" --batch-size 64 --workers 8
"$PYTHON" -m youwei_works.ijbc_target --report "$IJBC_OUT/report.json" --weight-scale-bits 32 --output "$IJBC_OUT/target_96.json"
