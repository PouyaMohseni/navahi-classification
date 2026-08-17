#!/bin/bash
#SBATCH --job-name=navahi-three
#SBATCH --account=def-ichiro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1:30:00
#SBATCH --output=logs/three_%j.out
#SBATCH --error=logs/three_%j.err
set -e
mkdir -p logs
S=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$S/datasets/Navahi
export NAVAHI_FEATURES_DIR=$S/navahi-features
export NAVAHI_FEATURES_DUAL_DIR=$S/navahi-features-dual
export HF_HOME=$S/hf-cache
export TRANSFORMERS_OFFLINE=1
module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $S/navahi-classification
# all train_g-only models, so val_g and test are genuine holdouts
for SP in val val_g test; do
  python src/dump_logits.py --split $SP \
    --mert_ckpt $S/navahi-checkpoints-grouped/best_model.pt \
    --vocal_dir $S/navahi-vocal-gs-grouped \
    --out $S/navahi-logits-three/${SP}.npz
done
echo "three-model dumps complete."
