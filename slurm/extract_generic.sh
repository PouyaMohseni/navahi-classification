#!/bin/bash
#
# Stronger / raw-audio encoders, all on unseparated audio.
#
#   tasks 0-2  MERT-v1-330M   (24 layers, 1024-d) — a larger encoder, since
#              features are the measured bottleneck: a transformer head lost to
#              the MLP and every model hits ~99% train accuracy.
#   tasks 3-5  wav2vec2-xlsr-53 on RAW audio — the current vocal stream runs on
#              Demucs vocals, but separation measurably hurts here (LID 48.4%
#              raw vs 43.2% separated; triple-stream -4.6 points).
#
#   sbatch slurm/extract_generic.sh
#
#SBATCH --job-name=navahi-extgen
#SBATCH --account=def-ichiro
#SBATCH --array=0-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=5:00:00
#SBATCH --output=logs/extgen_%A_%a.out
#SBATCH --error=logs/extgen_%A_%a.err

set -e
mkdir -p logs

SCRATCH=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$SCRATCH/datasets/Navahi
export HF_HOME=$SCRATCH/hf-cache
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate
cd $SCRATCH/navahi-classification

SPLITS=(train val test)
if [ "$SLURM_ARRAY_TASK_ID" -lt 3 ]; then
    SPLIT=${SPLITS[$SLURM_ARRAY_TASK_ID]}
    MODEL="m-a-p/MERT-v1-330M"; SR=24000
    OUT=$SCRATCH/navahi-features-mert330
else
    SPLIT=${SPLITS[$((SLURM_ARRAY_TASK_ID - 3))]}
    MODEL="facebook/wav2vec2-large-xlsr-53"; SR=16000
    OUT=$SCRATCH/navahi-features-xlsr-raw
fi

echo "extract $MODEL @ ${SR}Hz  split=$SPLIT -> $OUT"
python src/extract_features_generic.py \
    --split "$SPLIT" --model "$MODEL" --sr "$SR" --out_dir "$OUT"
echo "done $SPLIT"
