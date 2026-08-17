#!/bin/bash
#SBATCH --job-name=navahi-mpart
#SBATCH --account=def-ichiro
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=logs/mpart_%A_%a.out
#SBATCH --error=logs/mpart_%A_%a.err
set -e
mkdir -p logs
S=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$S/datasets/Navahi
export NAVAHI_FEATURES_DIR=$S/navahi-features
module load python/3.11
source ~/navahi-venv/bin/activate
cd $S/navahi-classification
SP=(train_g val_g train test_simplified)
python src/multipart_features.py --split ${SP[$SLURM_ARRAY_TASK_ID]} \
       --out $S/navahi-features-multipart
