#!/bin/bash
#
# CPU twin of slurm/ablations.sh. The work is small MLPs over cached features,
# so it is closer to I/O-bound than compute-bound; CPU queues are usually much
# shorter than GPU ones. Whichever of the two starts first wins — cancel the
# other. Writes to a separate results file so the two cannot clobber each other.
#SBATCH --job-name=navahi-ablcpu
#SBATCH --account=def-ichiro
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=11:00:00
#SBATCH --output=logs/ablcpu_%j.out
#SBATCH --error=logs/ablcpu_%j.err
set -e
mkdir -p logs results
S=/lustre07/scratch/pmohseni
export NAVAHI_ROOT=$S/datasets/Navahi
export NAVAHI_FEATURES_DIR=$S/navahi-features
export NAVAHI_FEATURES_DUAL_DIR=$S/navahi-features-dual
export NAVAHI_FEATURES_LID_DIR=$S/navahi-features-lid
export HF_HOME=$S/hf-cache
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
module load python/3.11
source ~/navahi-venv/bin/activate
cd $S/navahi-classification
python -c "import torch;torch.set_num_threads($SLURM_CPUS_PER_TASK)" 2>/dev/null || true
python src/best_and_ablations.py --out results/ablations_cpu.json
