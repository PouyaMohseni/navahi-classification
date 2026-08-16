#!/bin/bash
#SBATCH --job-name=navahi-phon
#SBATCH --account=def-ichiro
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/phon_%A_%a.out
#SBATCH --error=logs/phon_%A_%a.err
set -e
mkdir -p logs
SCRATCH=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$SCRATCH/datasets/Navahi
export NAVAHI_FEATURES_PHON_DIR=$SCRATCH/navahi-features-phon
export HF_HOME=$SCRATCH/hf-cache
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $SCRATCH/navahi-classification
SPLITS=(train val test)
python src/extract_phonotactic.py --split ${SPLITS[$SLURM_ARRAY_TASK_ID]}
