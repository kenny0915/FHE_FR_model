#!/usr/bin/env bash
#SBATCH --job-name=youwei-gauge-recovery
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --mem=192G
#SBATCH --time=01:15:00
#SBATCH --output=logs/youwei-gauge-recovery-%j.out
#SBATCH --error=logs/youwei-gauge-recovery-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${SMOKE:?successful corresponding8GPU smoke output}"
: "${INIT:?matching initialized state-gauge student}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"${PYTHON:-python}" -m youwei_works.audit_state_gauge_smoke --init "$INIT" --smoke "$SMOKE"
export STAGE=cyclic
bash scripts/slurm_train_block_dyadic_youwei.sh
