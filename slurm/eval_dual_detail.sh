#!/bin/bash
#
# Dual-stream late fusion detail report (full instrumental MERT + vocal).
# Reproduces the Phase-2 baseline with a per-class breakdown, so it can be
# compared class-by-class against slurm/eval_3stream.sh.
#
#   sbatch slurm/eval_dual_detail.sh
#
#SBATCH --job-name=navahi-fuse2
#SBATCH --account=def-ichiro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=logs/fuse2_%j.out
#SBATCH --error=logs/fuse2_%j.err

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

python src/late_fusion_eval.py \
    --mert_ckpt $SCRATCH/navahi-checkpoints-v5/best_model.pt \
    --vocal_dir $SCRATCH/navahi-vocal-gs \
    --split "$SPLIT" \
    --detail

echo "Dual fusion detail eval done for $SPLIT."
