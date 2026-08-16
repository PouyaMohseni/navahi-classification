#!/bin/bash
#
# Retrain on the album/artist-disjoint split (train_g / val_g) so that
# checkpoint selection tracks generalisation instead of album memorisation.
#
# The shipped val shares 100% of its albums with train, so argmax(val_acc)
# — how every best_model.pt in this project is chosen — has been selecting on
# a signal worth ~97% on val but ~74% on test. train_g/val_g fixes that;
# see src/build_grouped_split.py.
#
# Array layout:
#   0     MERT single-stream (full instrumental)
#   1-9   vocal grid, run_idx 0-8
#
#   sbatch slurm/retrain_grouped.sh
#
#SBATCH --job-name=navahi-regroup
#SBATCH --account=def-ichiro
#SBATCH --array=0-9
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=logs/regroup_%A_%a.out
#SBATCH --error=logs/regroup_%A_%a.err

set -e
mkdir -p logs

SCRATCH=/lustre07/scratch/pmohseni

export NAVAHI_ROOT=$SCRATCH/datasets/Navahi
export NAVAHI_FEATURES_DIR=$SCRATCH/navahi-features
export NAVAHI_FEATURES_DUAL_DIR=$SCRATCH/navahi-features-dual
export NAVAHI_FEATURES_TRIPLE_DIR=$SCRATCH/navahi-features-triple

export HF_HOME=$SCRATCH/hf-cache
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate

cd $SCRATCH/navahi-classification

# Override with --export=EPOCHS=30,MERT_OUT=...,VOCAL_OUT=... on resubmit.
MERT_OUT=${MERT_OUT:-$SCRATCH/navahi-checkpoints-grouped}
VOCAL_OUT=${VOCAL_OUT:-$SCRATCH/navahi-vocal-gs-grouped}
EPOCH_ARG=${EPOCHS:+--epochs $EPOCHS}

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    mkdir -p "$MERT_OUT"
    echo "Retraining MERT single-stream on train_g/val_g ${EPOCH_ARG}"
    python src/train.py \
        --train_split train_g \
        --val_split   val_g \
        --output      "$MERT_OUT" \
        $EPOCH_ARG
else
    RUN=$((SLURM_ARRAY_TASK_ID - 1))
    mkdir -p "$VOCAL_OUT"
    echo "Retraining vocal run $RUN on train_g/val_g ${EPOCH_ARG}"
    python src/train_vocal_grid.py \
        --run_idx     "$RUN" \
        --output_dir  "$VOCAL_OUT" \
        --train_split train_g \
        --val_split   val_g \
        $EPOCH_ARG
fi

echo "Task $SLURM_ARRAY_TASK_ID complete."
