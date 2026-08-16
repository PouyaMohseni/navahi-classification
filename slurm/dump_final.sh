#!/bin/bash
#SBATCH --job-name=navahi-dumpf
#SBATCH --account=def-ichiro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=logs/dumpf_%j.out
#SBATCH --error=logs/dumpf_%j.err
set -e
mkdir -p logs
SCRATCH=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$SCRATCH/datasets/Navahi
export NAVAHI_FEATURES_DIR=$SCRATCH/navahi-features
export NAVAHI_FEATURES_DUAL_DIR=$SCRATCH/navahi-features-dual
export HF_HOME=$SCRATCH/hf-cache
export TRANSFORMERS_OFFLINE=1
module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $SCRATCH/navahi-classification
for SPLIT in val_g test_simplified; do
  python src/dump_logits.py --split "$SPLIT" \
    --mert_ckpt $SCRATCH/navahi-checkpoints-final/best_model.pt \
    --vocal_dir $SCRATCH/navahi-vocal-final \
    --out $SCRATCH/navahi-logits-final/${SPLIT}.npz
done
echo "Final logit dump complete."
