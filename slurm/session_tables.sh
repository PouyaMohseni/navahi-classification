#!/bin/bash
#SBATCH --job-name=navahi-stab
#SBATCH --account=def-ichiro
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=4:00:00
#SBATCH --output=logs/stab_%A_%a.out
#SBATCH --error=logs/stab_%A_%a.err
set -e
mkdir -p logs results
S=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$S/datasets/Navahi
export NAVAHI_FEATURES_DIR=$S/navahi-features
export NAVAHI_FEATURES_LID_DIR=$S/navahi-features-lid
export NAVAHI_FEATURES_DUAL_DIR=$S/navahi-features-dual
export HF_HOME=$S/hf-cache
export TRANSFORMERS_OFFLINE=1
module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $S/navahi-classification
T=(S1 S2b S3 S4)
I=$SLURM_ARRAY_TASK_ID
python src/session_tables.py --table ${T[$I]} --out results/session_${T[$I]}.json
