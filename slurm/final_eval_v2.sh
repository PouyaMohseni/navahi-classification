#!/bin/bash
#SBATCH --job-name=navahi-fev2
#SBATCH --account=def-ichiro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --output=logs/fev2_%j.out
#SBATCH --error=logs/fev2_%j.err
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
python src/dump_streams.py --split test_simplified --out $S/navahi-logits-v2final/test_simplified.npz \
  --stream mert:$S/navahi-final2-mert/best_model.pt:$S/navahi-features:6,7,8 \
  --stream xlsrraw:$S/navahi-final2-xlsrraw/best_model.pt:$S/navahi-features-xlsr-raw:12,13,14
echo "v2 final dump complete."
