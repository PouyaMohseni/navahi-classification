#!/bin/bash
#SBATCH --job-name=navahi-selrule
#SBATCH --account=def-ichiro
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/selrule_%A_%a.out
#SBATCH --error=logs/selrule_%A_%a.err
set -e
mkdir -p logs results
S=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$S/datasets/Navahi
export NAVAHI_FEATURES_DIR=$S/navahi-features
export NAVAHI_FEATURES_DUAL_DIR=$S/navahi-features-dual
export NAVAHI_FEATURES_LID_DIR=$S/navahi-features-lid
export HF_HOME=$S/hf-cache
export TRANSFORMERS_OFFLINE=1
module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $S/navahi-classification
B=(class_weight none)
I=$SLURM_ARRAY_TASK_ID
python src/selection_rule.py --balance ${B[$I]} --out results/selection_rule_${B[$I]}.json
