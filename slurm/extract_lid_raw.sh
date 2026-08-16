#!/bin/bash
#
# Language-ID features on RAW (unseparated) audio, 20 s segments.
#
# Both choices are measured, not assumed (src/lid_variants.py, probe vs 12.5%
# chance):
#   vocals 5 s   37.4%
#   vocals 20 s  43.2%   longer segments help — LID wants utterance-length audio
#   raw    20 s  48.4%   skipping Demucs helps more than separation does
#
# That makes this the cheap path: no separation, just LID forward passes.
#
#   sbatch slurm/extract_lid_raw.sh
#
#SBATCH --job-name=navahi-lidraw
#SBATCH --account=def-ichiro
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=logs/lidraw_%A_%a.out
#SBATCH --error=logs/lidraw_%A_%a.err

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

echo "Raw LID extraction for split: $SPLIT (20 s segments, no Demucs)"
python src/extract_features_lid.py --split "$SPLIT" --raw --seconds 20
echo "Raw LID extraction done for $SPLIT."
