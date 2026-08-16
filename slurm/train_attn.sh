#!/bin/bash
#
# Attention/transformer model over cached MERT features, on train_g/val_g so it
# is directly comparable with the MLP baseline (MERT val_g 0.8284 window-level).
#
# Four variants, to separate architecture from class balancing:
#   0  d256 x2 layers
#   1  d256 x2 layers, inverse-frequency class weights
#   2  d384 x4 layers, class weights
#   3  d256 x2 layers, class weights, layer-dropout regularisation
#
#   sbatch slurm/train_attn.sh
#
#SBATCH --job-name=navahi-attn
#SBATCH --account=def-ichiro
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2:00:00
#SBATCH --output=logs/attn_%A_%a.out
#SBATCH --error=logs/attn_%A_%a.err

set -e
mkdir -p logs

SCRATCH=/lustre07/scratch/pmohseni

export NAVAHI_ROOT=$SCRATCH/datasets/Navahi
export NAVAHI_FEATURES_DIR=$SCRATCH/navahi-features

export HF_HOME=$SCRATCH/hf-cache
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate

cd $SCRATCH/navahi-classification

OUT=$SCRATCH/navahi-attn/run_$SLURM_ARRAY_TASK_ID
mkdir -p "$OUT"

case $SLURM_ARRAY_TASK_ID in
  0) EXTRA="--d_model 256 --n_layers 2" ;;
  1) EXTRA="--d_model 256 --n_layers 2 --balanced" ;;
  2) EXTRA="--d_model 384 --n_layers 4 --n_heads 6 --balanced" ;;
  3) EXTRA="--d_model 256 --n_layers 2 --balanced --layer_dropout 0.1 --dropout 0.3" ;;
esac

echo "attn run $SLURM_ARRAY_TASK_ID: $EXTRA"
python src/train_attn.py \
    --train_split train_g \
    --val_split   val_g \
    --epochs      30 \
    --output      "$OUT" \
    $EXTRA

echo "attn run $SLURM_ARRAY_TASK_ID complete."
