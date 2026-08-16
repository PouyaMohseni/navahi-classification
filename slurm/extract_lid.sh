#!/bin/bash
#
# Language-ID feature extraction (Demucs vocals -> MMS-LID-1024 posteriors).
# One array task per split.
#
#   cd $SCRATCH/navahi-classification
#   sbatch slurm/extract_lid.sh
#
# NOTE: MMS-LID weights must already be in $HF_HOME — compute nodes are offline.
# Pre-fetch on a login node with:
#   HF_HOME=$SCRATCH/hf-cache python -c \
#     "from huggingface_hub import snapshot_download; snapshot_download('facebook/mms-lid-1024')"
#
#SBATCH --job-name=navahi-lid
#SBATCH --account=def-ichiro
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=5:00:00
#SBATCH --output=logs/lid_%A_%a.out
#SBATCH --error=logs/lid_%A_%a.err

set -e
mkdir -p logs

SCRATCH=/lustre07/scratch/pmohseni

export NAVAHI_ROOT=$SCRATCH/datasets/Navahi
export NAVAHI_FEATURES_LID_DIR=$SCRATCH/navahi-features-lid

export HF_HOME=$SCRATCH/hf-cache
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate

cd $SCRATCH/navahi-classification

SPLITS=(train val test)
SPLIT=${SPLITS[$SLURM_ARRAY_TASK_ID]}

echo "Starting LID extraction for split: $SPLIT"
python src/extract_features_lid.py --split "$SPLIT"
echo "LID extraction done for $SPLIT."
