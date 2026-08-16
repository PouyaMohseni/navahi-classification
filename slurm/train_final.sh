#!/bin/bash
#
# FINAL models: trained on the full 1287-file train split, with every
# hyperparameter already fixed on the album/artist-disjoint val_g.
#
# Selected on val_g (smoothed 5-epoch criterion, not argmax — the raw per-epoch
# curve swings +-0.08, i.e. +-13 of 167 files, so argmax picks the luckiest
# spike rather than a peak):
#
#   vocal config  run_06 (lr 2e-5, low layers)   smoothed 0.6992 @ ep19
#                 vs run_00 (lr 1e-4)            smoothed 0.6521 @ ep19
#                 (raw argmax made these look tied, 0.7256 vs 0.6950 — run_00's
#                  "best" was a lone spike at epoch 3)
#   vocal epochs  19
#   MERT epochs   26   (smoothed plateau ep18-27, peak 0.8309)
#
# --save_final is required: val_g is now inside the training data, so
# argmax(val_acc) checkpointing would be selecting on training data.
#
# Test is scored ONCE afterwards via src/final_fusion.py.
#
#   sbatch slurm/train_final.sh
#
#SBATCH --job-name=navahi-final
#SBATCH --account=def-ichiro
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=3:00:00
#SBATCH --output=logs/final_%A_%a.out
#SBATCH --error=logs/final_%A_%a.err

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

MERT_OUT=$SCRATCH/navahi-checkpoints-final
VOCAL_OUT=$SCRATCH/navahi-vocal-final

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    mkdir -p "$MERT_OUT"
    echo "FINAL MERT: full train split, 26 epochs, save_final"
    python src/train.py \
        --train_split train \
        --val_split   val_g \
        --epochs      26 \
        --save_final \
        --output      "$MERT_OUT"
else
    mkdir -p "$VOCAL_OUT"
    echo "FINAL vocal: run_06, full train split, 19 epochs, save_final"
    python src/train_vocal_grid.py \
        --run_idx     6 \
        --output_dir  "$VOCAL_OUT" \
        --train_split train \
        --val_split   val_g \
        --epochs      19 \
        --save_final
fi

echo "Final task $SLURM_ARRAY_TASK_ID complete."
