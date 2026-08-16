#!/bin/bash
#
# 3-stream late fusion evaluation (melodic + drums + vocal).
# Run after slurm/train_triple_grid.sh has finished all 18 array tasks.
#
#   cd $SCRATCH/navahi-classification
#   sbatch slurm/eval_3stream.sh
#
# Override the split with the first argument:
#   sbatch slurm/eval_3stream.sh test
#
#SBATCH --job-name=navahi-fuse3
#SBATCH --account=def-ichiro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=logs/fuse3_%j.out
#SBATCH --error=logs/fuse3_%j.err

set -e
mkdir -p logs

SPLIT=${1:-test_simplified}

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

python src/late_fusion_3stream_eval.py \
    --melodic_dir $SCRATCH/navahi-triple-gs \
    --drums_dir   $SCRATCH/navahi-triple-gs \
    --vocal_dir   $SCRATCH/navahi-vocal-gs \
    --split "$SPLIT" \
    --detail

echo "3-stream fusion eval done for $SPLIT."
