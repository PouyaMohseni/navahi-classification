#!/bin/bash
#SBATCH --job-name=navahi-fulltest
#SBATCH --account=def-ichiro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --output=logs/fulltest_%j.out
#SBATCH --error=logs/fulltest_%j.err
set -e
mkdir -p logs
S=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$S/datasets/Navahi
export NAVAHI_FEATURES_DIR=$S/navahi-features
export NAVAHI_FEATURES_DUAL_DIR=$S/navahi-features-dual
export HF_HOME=$S/hf-cache
export TRANSFORMERS_OFFLINE=1
module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $S/navahi-classification
# v1 pipeline: MERT-95M (raw) + xlsr on Demucs vocals
python src/dump_logits.py --split test \
  --mert_ckpt $S/navahi-checkpoints-final/best_model.pt \
  --vocal_dir $S/navahi-vocal-final \
  --out $S/navahi-logits-fulltest/v1_test.npz
# v2 pipeline: MERT-95M (raw) + xlsr on RAW audio
python src/dump_streams.py --split test --out $S/navahi-logits-fulltest/v2_test.npz \
  --stream mert:$S/navahi-final2-mert/best_model.pt:$S/navahi-features:6,7,8 \
  --stream xlsrraw:$S/navahi-final2-xlsrraw/best_model.pt:$S/navahi-features-xlsr-raw:12,13,14
echo "full-test dumps complete."
