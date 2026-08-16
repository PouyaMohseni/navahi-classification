#!/bin/bash
#
# Extract drums and melodic MERT features (triple-stream pipeline).
# Processes train/val/test as a SLURM array (one task per split).
# Vocal features already exist in features_dual/ — not re-extracted.
#
# Submit from the LOGIN NODE:
#   cd $SCRATCH/navahi-classification
#   sbatch slurm/extract_triple.sh
#
# After extraction finishes, run the training grid:
#   sbatch slurm/train_triple_grid.sh
#
#SBATCH --job-name=navahi-extract-triple
#SBATCH --account=def-ichiro
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/extract_triple_%A_%a.out
#SBATCH --error=logs/extract_triple_%A_%a.err

set -e
mkdir -p logs

SCRATCH=/lustre07/scratch/pmohseni

export NAVAHI_ROOT=$SCRATCH/datasets/Navahi
export NAVAHI_FEATURES_DUAL_DIR=$SCRATCH/navahi-features-dual
export NAVAHI_FEATURES_TRIPLE_DIR=$SCRATCH/navahi-features-triple

export HF_HOME=$SCRATCH/hf-cache
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate

cd $SCRATCH/navahi-classification
mkdir -p "$NAVAHI_FEATURES_TRIPLE_DIR"

SPLITS=(train val test)
SPLIT=${SPLITS[$SLURM_ARRAY_TASK_ID]}

echo "Extracting triple features for split: $SPLIT"
python src/extract_features_triple.py --split "$SPLIT"

echo "Triple extraction done for $SPLIT."
