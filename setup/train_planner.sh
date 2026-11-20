#!/bin/bash
#SBATCH --job-name=train_planner
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# [NEW] Train diffuser's planner with its own config (config/maze2d.py: maze2d-large-v1 is
# horizon 384, 256 diffusion steps, 2M training steps). Not needed to reproduce the results:
# checkpoints/planner/ holds the trained model. train.py cannot resume.
# usage, from the repo root:  sbatch setup/train_planner.sh [dataset]
set -euo pipefail
R=${DIFFUSER_LENS_ROOT:-$(pwd)}
cd $R/diffuser
source activate_env.sh
[ -L logs/${1:-maze2d-large-v1} ] && { echo "logs/${1:-maze2d-large-v1} links to the shipped checkpoint; remove the link to train your own"; exit 1; }
python scripts/train.py --config config.maze2d --dataset ${1:-maze2d-large-v1}
