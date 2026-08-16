#!/bin/bash
#SBATCH --job-name=navahi-pinx
#SBATCH --account=def-ichiro
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --output=logs/pinx_%A_%a.out
#SBATCH --error=logs/pinx_%A_%a.err
set -e
mkdir -p logs
SCRATCH=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$SCRATCH/datasets/Navahi
export NAVAHI_FEATURES_DIR=$SCRATCH/navahi-features-xlsr-raw
export HF_HOME=$SCRATCH/hf-cache
export TRANSFORMERS_OFFLINE=1
module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $SCRATCH/navahi-classification
LS=("6 7 8" "12 13 14"); NM=(low mid)
I=$SLURM_ARRAY_TASK_ID
OUT=$SCRATCH/navahi-newfeat/xlsrraw_${NM[$I]}_e45
mkdir -p "$OUT"
echo "xlsrraw ${NM[$I]} 45 epochs (smoothed peak was at ep25, still climbing)"
python src/train.py --train_split train_g --val_split val_g \
  --layers ${LS[$I]} --lr 2e-5 --epochs 45 --output "$OUT"
