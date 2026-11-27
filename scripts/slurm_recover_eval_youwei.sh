#!/usr/bin/env bash
#SBATCH --job-name=youwei-recover-eval
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --time=02:00:00
#SBATCH --output=logs/youwei-recover-eval-%j.out
#SBATCH --error=logs/youwei-recover-eval-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from repo root}"
: "${ADAFACE_REPO:?author source checkout}"
: "${DATA_ROOT:?parent directory of training data}"
: "${VAL_ROOT:?directory containing verification .bin files}"
: "${TEACHER:?original isotropic checkpoint}"
: "${OUT:?new experiment directory}"
PYTHON="${PYTHON:-python}"
[[ ! -e "$OUT" ]] || { echo "OUT already exists: $OUT"; exit 1; }
mkdir -p "$OUT"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# Evaluate both starting points with identical protocol on separate GPUs.
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m youwei_works.evaluate_verification \
    --checkpoint "$TEACHER" --mode original --data "$VAL_ROOT" \
    --output "$OUT/original.json" > "$OUT/original.log" 2>&1 &
original_pid=$!
CUDA_VISIBLE_DEVICES=1 "$PYTHON" -m youwei_works.evaluate_verification \
    --checkpoint "$TEACHER" --mode cyclic --data "$VAL_ROOT" --report-invalid \
    --output "$OUT/cyclic_init.json" > "$OUT/cyclic_init.log" 2>&1 &
cyclic_pid=$!
# Build the author's RecordIO index once, before eight DDP ranks need it.
"$PYTHON" -c 'import os; from youwei_works.author_data import load_author_dataset_builder; builder=load_author_dataset_builder(os.environ["ADAFACE_REPO"]); dataset=builder(os.environ["DATA_ROOT"], os.environ.get("DATASET", "ms1m-retinaface-t1"), augment=False); print("Training images:", len(dataset), flush=True)'
wait "$original_pid"
wait "$cyclic_pid"
export STAGE=cyclic
export INIT="$TEACHER"
export EPOCHS="${EPOCHS:-2}"
export STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-500}"
export LR="${LR:-0.00001}"
export BN_CALIBRATION_IMAGES="${BN_CALIBRATION_IMAGES:-512}"
export INITIAL_GATE_SCALE="${INITIAL_GATE_SCALE:-0.5}"
experiment_out="$OUT"
export OUT="$experiment_out/recovery"
training_status=0
bash scripts/slurm_train_youwei_cyclic_qat.sh || training_status=$?
# A failed later epoch may still have a complete earlier-epoch checkpoint.
# Evaluate it, preserving both its saved step and the nonzero training status.
"$PYTHON" -c 'import json,sys; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps({"training_exit_code":int(sys.argv[2])},indent=2))' "$experiment_out/training_status.json" "$training_status"
[[ -f "$OUT/student_final.pt" ]] || { echo 'No completed recovery checkpoint to evaluate'; exit 1; }
if [[ -f "$OUT/student_calibrated.pt" ]]; then
    CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m youwei_works.evaluate_verification \
        --checkpoint "$OUT/student_calibrated.pt" --mode cyclic --data "$VAL_ROOT" \
        --output "$experiment_out/initialized.json" > "$experiment_out/initialized.log" 2>&1
fi
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m youwei_works.evaluate_verification \
    --checkpoint "$OUT/student_final.pt" --mode cyclic --data "$VAL_ROOT" \
    --output "$experiment_out/recovered.json" > "$experiment_out/recovered.log" 2>&1
echo "Completed recovery and verification: $experiment_out"
exit "$training_status"
