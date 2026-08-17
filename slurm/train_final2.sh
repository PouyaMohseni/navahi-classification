#!/bin/bash
#
# FINAL v2: full 1287-file training, raw-audio streams, val_g-pinned epochs.
#   task 0  MERT-95M   raw audio, layers 6,7,8    11 epochs (smoothed val_g peak)
#   task 1  xlsr       raw audio, layers 12,13,14 28 epochs (smoothed val_g peak)
# Both --save_final: val_g is inside this training data.
#SBATCH --job-name=navahi-final2
#SBATCH --account=def-ichiro
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --output=logs/final2_%A_%a.out
#SBATCH --error=logs/final2_%A_%a.err
set -e
mkdir -p logs
SCRATCH=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$SCRATCH/datasets/Navahi
export HF_HOME=$SCRATCH/hf-cache
export TRANSFORMERS_OFFLINE=1
module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $SCRATCH/navahi-classification
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
  export NAVAHI_FEATURES_DIR=$SCRATCH/navahi-features
  python src/train.py --train_split train --val_split val_g --layers 6 7 8 \
    --epochs 11 --save_final --output $SCRATCH/navahi-final2-mert
else
  export NAVAHI_FEATURES_DIR=$SCRATCH/navahi-features-xlsr-raw
  python src/train.py --train_split train --val_split val_g --layers 12 13 14 \
    --lr 2e-5 --epochs 28 --save_final --output $SCRATCH/navahi-final2-xlsrraw
fi
