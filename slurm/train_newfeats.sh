#!/bin/bash
#
# Train MLP heads on the two new raw-audio feature sets, on train_g/val_g so
# results are directly comparable with the existing streams:
#     MERT-95M  (Demucs-free)      val_g 0.8284 window-level
#     xlsr on Demucs vocals        val_g 0.6992 (smoothed, run_06)
#
#   tasks 0-2  wav2vec2-xlsr on RAW audio, layers low/mid/high
#   tasks 3-5  MERT-v1-330M on raw audio,  layers low/mid/high
#
# Both encoders emit 25 hidden states at 1024-d, so they share the vocal grid's
# layer sets. A probe comparison already suggested MERT-330M ties 95M (41.94%
# both) while raw xlsr beats Demucs xlsr (41.29% vs 34.19%); this checks those
# with real trained heads.
#
#   sbatch slurm/train_newfeats.sh
#
#SBATCH --job-name=navahi-newfeat
#SBATCH --account=def-ichiro
#SBATCH --array=0-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2:00:00
#SBATCH --output=logs/newfeat_%A_%a.out
#SBATCH --error=logs/newfeat_%A_%a.err

set -e
mkdir -p logs

SCRATCH=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$SCRATCH/datasets/Navahi
export HF_HOME=$SCRATCH/hf-cache
export TRANSFORMERS_OFFLINE=1

module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $SCRATCH/navahi-classification

LAYERSETS=("6 7 8" "12 13 14" "19 20 21")
NAMES=(low mid high)

if [ "$SLURM_ARRAY_TASK_ID" -lt 3 ]; then
    I=$SLURM_ARRAY_TASK_ID
    export NAVAHI_FEATURES_DIR=$SCRATCH/navahi-features-xlsr-raw
    TAG=xlsrraw
else
    I=$((SLURM_ARRAY_TASK_ID - 3))
    export NAVAHI_FEATURES_DIR=$SCRATCH/navahi-features-mert330
    TAG=mert330
fi

OUT=$SCRATCH/navahi-newfeat/${TAG}_${NAMES[$I]}
mkdir -p "$OUT"

echo "$TAG layers=${LAYERSETS[$I]} (${NAMES[$I]}) on train_g/val_g"
python src/train.py \
    --train_split train_g \
    --val_split   val_g \
    --layers      ${LAYERSETS[$I]} \
    --lr          2e-5 \
    --epochs      20 \
    --output      "$OUT"

echo "done $TAG ${NAMES[$I]}"
