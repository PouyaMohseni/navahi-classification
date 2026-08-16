#!/bin/bash
#
# Pin the epoch count for the final model, on the clean split.
#
# The 10-epoch grid left the two leading vocal configs in incomparable states:
# run_06 (lr 2e-5, low) peaked at epoch 10 — the last one, still climbing —
# while run_00 (lr 1e-4, low) peaked at epoch 3 and then declined. Their val_g
# scores (0.6976 vs 0.6950) are therefore not a fair comparison, and neither
# gives an epoch count to use when retraining on the full train split.
#
# Runs both to 25 epochs so val_g can choose the config AND its epoch.
#
#   sbatch slurm/pin_epochs.sh
#
#SBATCH --job-name=navahi-pin
#SBATCH --account=def-ichiro
#SBATCH --array=0,6
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=3:00:00
#SBATCH --output=logs/pin_%A_%a.out
#SBATCH --error=logs/pin_%A_%a.err

set -e
mkdir -p logs

SCRATCH=/lustre07/scratch/pmohseni

export NAVAHI_ROOT=$SCRATCH/datasets/Navahi
export NAVAHI_FEATURES_DIR=$SCRATCH/navahi-features
export NAVAHI_FEATURES_DUAL_DIR=$SCRATCH/navahi-features-dual

export HF_HOME=$SCRATCH/hf-cache
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate

cd $SCRATCH/navahi-classification

OUT=$SCRATCH/navahi-vocal-gs-pin
mkdir -p "$OUT"

echo "Pinning epochs for vocal run $SLURM_ARRAY_TASK_ID (25 epochs, train_g/val_g)"
python src/train_vocal_grid.py \
    --run_idx     "$SLURM_ARRAY_TASK_ID" \
    --output_dir  "$OUT" \
    --train_split train_g \
    --val_split   val_g \
    --epochs      25

echo "Pin run $SLURM_ARRAY_TASK_ID complete."
