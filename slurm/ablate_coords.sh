#!/bin/bash
#
# Does the lat/lon auxiliary objective help?
# Coordinates are not a relabelling of the class: each class spans 2-6 distinct
# coordinate pairs (within-class std 0.058 vs 0.217 overall), so the regression
# head sees province-level geography the 8-way label does not encode.
# Sweep lambda_reg on train_g/val_g, for both feature sets.
#SBATCH --job-name=navahi-coord
#SBATCH --account=def-ichiro
#SBATCH --array=0-9
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1:30:00
#SBATCH --output=logs/coord_%A_%a.out
#SBATCH --error=logs/coord_%A_%a.err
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
LAM=(0.0 0.25 0.5 1.0 2.0)
I=$((SLURM_ARRAY_TASK_ID % 5))
if [ "$SLURM_ARRAY_TASK_ID" -lt 5 ]; then
  export NAVAHI_FEATURES_DIR=$S/navahi-features; LAYERS="6 7 8"; LR=2e-5; TAG=mert
else
  export NAVAHI_FEATURES_DIR=$S/navahi-features-xlsr-raw; LAYERS="12 13 14"; LR=2e-5; TAG=xlsrraw
fi
OUT=$S/navahi-coordablate/${TAG}_lam${LAM[$I]}
mkdir -p "$OUT"
echo "coord ablation: $TAG lambda_reg=${LAM[$I]}"
python src/train.py --train_split train_g --val_split val_g \
  --layers $LAYERS --lr $LR --epochs 20 --lambda_reg ${LAM[$I]} --output "$OUT"
