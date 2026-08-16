#!/bin/bash
#
# Train 18 MERT classifier configs on drums and melodic stems.
# Grid: 2 streams × 3 lr × 3 layer_sets = 18 array tasks.
#   indices 0-8:  drums
#   indices 9-17: melodic
#
# Submit from the LOGIN NODE after extract_triple.sh finishes:
#   cd $SCRATCH/navahi-classification
#   sbatch slurm/train_triple_grid.sh
#
# After all jobs finish, run 3-stream late fusion evaluation:
#   python src/late_fusion_3stream_eval.py \
#       --melodic_dir $SCRATCH/navahi-triple-gs \
#       --drums_dir   $SCRATCH/navahi-triple-gs \
#       --vocal_dir   $SCRATCH/navahi-vocal-gs \
#       --split test_simplified
#
#SBATCH --job-name=navahi-triple
#SBATCH --account=def-ichiro
#SBATCH --array=0-17
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:30:00
#SBATCH --output=logs/triple_%A_%a.out
#SBATCH --error=logs/triple_%A_%a.err

set -e
mkdir -p logs

SCRATCH=/lustre07/scratch/pmohseni
TRIPLE_GS_DIR=$SCRATCH/navahi-triple-gs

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
mkdir -p "$TRIPLE_GS_DIR"

echo "Starting triple run $SLURM_ARRAY_TASK_ID / 17"
python src/train_triple_grid.py \
    --run_idx    "$SLURM_ARRAY_TASK_ID" \
    --output_dir "$TRIPLE_GS_DIR"

echo "Triple run $SLURM_ARRAY_TASK_ID complete."
