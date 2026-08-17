#!/bin/bash
#SBATCH --job-name=navahi-repro
#SBATCH --account=def-ichiro
#SBATCH --array=0-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=4:00:00
#SBATCH --output=logs/repro_%A_%a.out
#SBATCH --error=logs/repro_%A_%a.err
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
# 0,1,2 = tables 3,4,5 original protocol ; 3,4,5 = same, corrected protocol
T=(3 4 5 3 4 5)
P=(original original original corrected corrected corrected)
I=$SLURM_ARRAY_TASK_ID
python src/reproduce_paper.py --table ${T[$I]} --protocol ${P[$I]} \
  --test_split test --out results/table${T[$I]}_${P[$I]}.json
