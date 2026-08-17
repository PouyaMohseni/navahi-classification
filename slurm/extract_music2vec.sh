#!/bin/bash
#SBATCH --job-name=navahi-m2v
#SBATCH --account=def-ichiro
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/m2v_%A_%a.out
#SBATCH --error=logs/m2v_%A_%a.err
set -e
mkdir -p logs
S=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$S/datasets/Navahi
export HF_HOME=$S/hf-cache
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $S/navahi-classification
SP=(train val test)
python src/extract_features_generic.py --split ${SP[$SLURM_ARRAY_TASK_ID]} \
  --model m-a-p/music2vec-v1 --sr 16000 --out_dir $S/navahi-features-music2vec
