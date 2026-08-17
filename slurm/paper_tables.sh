#!/bin/bash
#
# Paper tables 3-6 on the ORIGINAL structure: train / val / test.
# Reports window-level and track-level majority vote, on both test splits.
#SBATCH --job-name=navahi-ptab
#SBATCH --account=def-ichiro
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=6:00:00
#SBATCH --output=logs/ptab_%A_%a.out
#SBATCH --error=logs/ptab_%A_%a.err
set -e
mkdir -p logs results
S=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$S/datasets/Navahi
export NAVAHI_FEATURES_DIR=$S/navahi-features
export HF_HOME=$S/hf-cache
export TRANSFORMERS_OFFLINE=1
module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $S/navahi-classification
T=(3 4 5 6)
I=$SLURM_ARRAY_TASK_ID
python src/reproduce_paper.py --table ${T[$I]} --protocol original \
  --test_split both --out results/paper_table${T[$I]}.json
