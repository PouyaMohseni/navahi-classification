#!/bin/bash
#
# Head-to-head probe of language-ID feature variants (src/lid_variants.py).
# Requires slurm/extract_lid.sh to have cached vocal stems for val and test.
#
#   sbatch slurm/lid_variants.sh
#
#SBATCH --job-name=navahi-lidvar
#SBATCH --account=def-ichiro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=logs/lidvar_%j.out
#SBATCH --error=logs/lidvar_%j.err

set -e
mkdir -p logs

SCRATCH=/lustre07/scratch/pmohseni

export NAVAHI_ROOT=$SCRATCH/datasets/Navahi
export NAVAHI_FEATURES_DIR=$SCRATCH/navahi-features
export NAVAHI_FEATURES_LID_DIR=$SCRATCH/navahi-features-lid

export HF_HOME=$SCRATCH/hf-cache
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate

cd $SCRATCH/navahi-classification

python src/lid_variants.py \
    --variants post_5s post_20s embed_20s raw_20s embed_raw \
    --train_split val \
    --test_split  test_simplified

echo "LID variant probe complete."
