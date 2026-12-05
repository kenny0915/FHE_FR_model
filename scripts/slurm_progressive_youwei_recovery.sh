#!/usr/bin/env bash
#SBATCH --job-name=youwei-progressive
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --mem=192G
#SBATCH --time=04:00:00
#SBATCH --output=logs/youwei-progressive-%j.out
#SBATCH --error=logs/youwei-progressive-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from repo root}"
: "${ADAFACE_REPO:?author source checkout}"
: "${DATA_ROOT:?training dataset parent}"
: "${VAL_ROOT:?verification bin directory}"
: "${TEACHER:?original isotropic checkpoint}"
: "${REFERENCE:?original five-set verification JSON}"
: "${OUT:?new recovery output directory}"
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
extra=()
if [[ "${SMOKE_UPDATES:-0}" != 0 ]]; then
    extra+=(--smoke-updates "$SMOKE_UPDATES")
fi
if [[ -n "${INIT:-}" ]]; then
    extra+=(--init "$INIT")
fi
if [[ -n "${ENCODER_EVIDENCE:-}" ]]; then
    extra+=(--encoder-evidence "$ENCODER_EVIDENCE")
fi
if [[ "${NO_EARLY_STOP:-0}" == 1 ]]; then
    extra+=(--no-early-stop)
fi
if [[ "${SCREEN_STUDENT_BATCHES:-0}" == 1 ]]; then
    extra+=(--screen-student-batches)
fi
if [[ "${TRAIN_HEAD:-0}" == 1 ]]; then
    extra+=(--train-head)
fi
if [[ -n "${IDENTITY_PROTOTYPES:-}" ]]; then
    extra+=(--identity-prototypes "$IDENTITY_PROTOTYPES" --prototype-weight "${PROTOTYPE_WEIGHT:?}"
            --prototype-margin "${PROTOTYPE_MARGIN:-0.2}" --prototype-scale "${PROTOTYPE_SCALE:-32}")
fi
if [[ "${COORDINATE_GRAD_CLIP:-0}" == 1 ]]; then
    extra+=(--coordinate-grad-clip)
fi
if [[ "${SKIP_UNSAFE_GRADIENTS:-0}" == 1 ]]; then
    extra+=(--skip-unsafe-gradients)
fi
if [[ "${UNWEIGHTED_SKIP:-0}" == 1 ]]; then
    extra+=(--unweighted-skip)
fi
if [[ "${SKIP_TRANSITION_STEPS:-0}" != 0 ]]; then
    extra+=(--skip-transition-steps "$SKIP_TRANSITION_STEPS")
    if [[ -n "${SKIP_ANCHOR:-}" ]]; then
        extra+=(--skip-anchor "$SKIP_ANCHOR")
    fi
fi
if [[ "${FOLDED_MASKS:-0}" == 1 ]]; then
    extra+=(--folded-masks --folded-skip-bits "${FOLDED_SKIP_BITS:-17}"
            --rescale-proxy-bits "${RESCALE_PROXY_BITS:-0}")
    if [[ -n "${FOLDED_DW_BITS:-}" ]]; then
        extra+=(--folded-dw-bits "$FOLDED_DW_BITS")
    fi
    if [[ "${FOLDED_RAW_DW:-0}" == 1 ]]; then
        extra+=(--folded-raw-dw)
    fi
fi
if [[ "${WEIGHTED_SUM_DW:-0}" == 1 ]]; then
    extra+=(--weighted-sum-dw)
fi
if [[ "${DYADIC_SKIP:-0}" == 1 ]]; then
    extra+=(--dyadic-skip)
fi
if [[ "${FREEZE_DYADIC_SKIPS:-0}" == 1 ]]; then
    extra+=(--freeze-dyadic-skips)
fi
if [[ "${WEIGHTED_SUM_DW:-0}" == 1 || "${DYADIC_SKIP:-0}" == 1 ]]; then
    extra+=(--weighted-sum-skip-bits "${WEIGHTED_SUM_SKIP_BITS:-8}"
            --weighted-sum-warm-steps "${WEIGHTED_SUM_WARM_STEPS:-1000}"
            --weighted-sum-extra-bits "${WEIGHTED_SUM_EXTRA_BITS:-8}")
    if [[ "${WEIGHTED_SUM_RESCALE_PROXY:-0}" == 1 ]]; then
        extra+=(--weighted-sum-rescale-proxy)
    fi
fi
if [[ "${STAGE:-cyclic}" == qat && "${EVAL_INIT:-0}" == 1 ]]; then
    CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m youwei_works.evaluate_verification \
        --checkpoint "${INIT:-$TEACHER}" --mode cyclic --qat on --report-invalid \
        --data "$VAL_ROOT" --output "${OUT}_ptq.json"
fi
"$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 \
    -m youwei_works.train_progressive_recovery \
    --stage "${STAGE:-cyclic}" \
    --teacher "$TEACHER" --adaface-repo "$ADAFACE_REPO" \
    --data-root "$DATA_ROOT" --dataset "${DATASET:-ms1m-retinaface-t1}" \
    --lowres-prob "${LOWRES_PROB:-0}" --photo-prob "${PHOTO_PROB:-0}" \
    --validation "$VAL_ROOT" --reference "$REFERENCE" --output "$OUT" \
    --steps "${STEPS:-10000}" --local-steps "${LOCAL_STEPS:-1000}" \
    --ramp-steps "${RAMP_STEPS:-4000}" --batch-size "${BATCH:-32}" \
    --workers "${WORKERS:-8}" --lr "${LR:-0.0001}" \
    --feature-weight "${FEATURE_WEIGHT:-1}" --embedding-weight "${EMBEDDING_WEIGHT:-0.1}" \
    --nmse-weight "${NMSE_WEIGHT:-0.1}" \
    --initial-mix "${INITIAL_MIX:-0}" \
    --seed "${SEED:-42}" \
    --eval-every "${EVAL_EVERY:-1000}" --tolerance "${TOLERANCE:-0.005}" "${extra[@]}"
