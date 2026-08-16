#!/bin/bash
#
# Cache logits for the checkpoints retrained on the album/artist-disjoint split
# (slurm/retrain_grouped.sh), on val_g + test_simplified.
#
# With these, src/fusion_analysis.py can finally do honest selection: val_g
# shares no album or artist with train_g, so ranking configurations on it is
# meaningful in a way the shipped val split never was.
#
#   sbatch slurm/dump_logits_grouped.sh
#
#SBATCH --job-name=navahi-dumpg
#SBATCH --account=def-ichiro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=logs/dumpg_%j.out
#SBATCH --error=logs/dumpg_%j.err

set -e
mkdir -p logs

SCRATCH=/lustre07/scratch/pmohseni

export NAVAHI_ROOT=$SCRATCH/datasets/Navahi
export NAVAHI_FEATURES_DIR=$SCRATCH/navahi-features
export NAVAHI_FEATURES_DUAL_DIR=$SCRATCH/navahi-features-dual
export NAVAHI_FEATURES_TRIPLE_DIR=$SCRATCH/navahi-features-triple

export HF_HOME=$SCRATCH/hf-cache
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

module load python/3.11
module load cuda/12.2
source ~/navahi-venv/bin/activate

cd $SCRATCH/navahi-classification

for SPLIT in val_g test_simplified; do
    echo "=============== $SPLIT ==============="
    python src/dump_logits.py \
        --split      "$SPLIT" \
        --mert_ckpt  $SCRATCH/navahi-checkpoints-grouped/best_model.pt \
        --vocal_dir  $SCRATCH/navahi-vocal-gs-grouped \
        --out        $SCRATCH/navahi-logits-grouped/${SPLIT}.npz
done

echo "Grouped logit dump complete."
