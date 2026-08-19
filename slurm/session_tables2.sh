#!/bin/bash
#SBATCH --job-name=navahi-stab2
#SBATCH --account=def-ichiro
#SBATCH --array=0-7
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=logs/stab2_%A_%a.out
#SBATCH --error=logs/stab2_%A_%a.err
set -e
mkdir -p logs results
S=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$S/datasets/Navahi
export NAVAHI_FEATURES_DIR=$S/navahi-features
export NAVAHI_FEATURES_DUAL_DIR=$S/navahi-features-dual
export NAVAHI_FEATURES_TRIPLE_DIR=$S/navahi-features-triple
export NAVAHI_FEATURES_LID_DIR=$S/navahi-features-lid
export HF_HOME=$S/hf-cache
export TRANSFORMERS_OFFLINE=1
module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $S/navahi-classification
T=(S5 S6 S7 S8 S9 S10 S11 S12)
I=$SLURM_ARRAY_TASK_ID
python src/session_tables2.py --table ${T[$I]} --out results/session_${T[$I]}.json
