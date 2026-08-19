#!/bin/bash
#SBATCH --job-name=navahi-stage
#SBATCH --account=def-ichiro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=11:00:00
#SBATCH --output=logs/stage%x_%j.out
#SBATCH --error=logs/stage%x_%j.err
set -e
mkdir -p logs results
S=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$S/datasets/Navahi
export NAVAHI_FEATURES_DIR=$S/navahi-features
export NAVAHI_FEATURES_DUAL_DIR=$S/navahi-features-dual
export NAVAHI_FEATURES_TRIPLE_DIR=$S/navahi-features-triple
export NAVAHI_FEATURES_LID_DIR=$S/navahi-features-lid
export HF_HOME=$S/hf-cache
export TRANSFORMERS_OFFLINE=1
module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $S/navahi-classification
python src/staged_selection.py --stage $STAGE
