#!/bin/bash
#
# Cache window-level logits for all streams on val + test_simplified.
# Run once; src/fusion_analysis.py then iterates on CPU with no GPU cost.
#
#   sbatch slurm/dump_logits.sh
#
#SBATCH --job-name=navahi-dump
#SBATCH --account=def-ichiro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=logs/dump_%j.out
#SBATCH --error=logs/dump_%j.err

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

for SPLIT in val test_simplified; do
    echo "=============== $SPLIT ==============="
    python src/dump_logits.py \
        --split      "$SPLIT" \
        --mert_ckpt  $SCRATCH/navahi-checkpoints-v5/best_model.pt \
        --vocal_dir  $SCRATCH/navahi-vocal-gs \
        --triple_dir $SCRATCH/navahi-triple-gs \
        --out        $SCRATCH/navahi-logits/${SPLIT}.npz
done

echo "Logit dump complete."
