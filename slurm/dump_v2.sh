#!/bin/bash
#SBATCH --job-name=navahi-dumpv2
#SBATCH --account=def-ichiro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --output=logs/dumpv2_%j.out
#SBATCH --error=logs/dumpv2_%j.err
set -e
mkdir -p logs
S=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$S/datasets/Navahi
export HF_HOME=$S/hf-cache
export TRANSFORMERS_OFFLINE=1
module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $S/navahi-classification
# train_g-only models -> val_g is a clean holdout for weight selection
for SP in val_g test_simplified; do
  python src/dump_streams.py --split $SP --out $S/navahi-logits-v2sel/${SP}.npz \
    --stream mert:$S/navahi-checkpoints-grouped/best_model.pt:$S/navahi-features:6,7,8 \
    --stream xlsrraw:$S/navahi-newfeat/xlsrraw_mid_e45/best_model.pt:$S/navahi-features-xlsr-raw:12,13,14
done
echo "v2 selection dump complete."
