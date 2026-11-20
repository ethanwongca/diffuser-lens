#!/bin/bash
#SBATCH --job-name=check_install
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# [NEW] Checks the install with the shipped planner and SAEs, then runs activation
# patching on a tiny set of plans to exercise the experiment code.
# usage, from the repo root:  sbatch setup/check_install.sh   (or: bash setup/check_install.sh)
set -euo pipefail
R=${DIFFUSER_LENS_ROOT:-$(pwd)}
export DIFFUSER_LENS_ROOT=$R
source $R/diffuser/activate_env.sh
cd $R/diffuser
python ../src/scripts/check_install.py
python ../src/scripts/patch.py --dataset maze2d-large-v1 --block model.mid_block2 \
    --pairs $R/results/maze2d-large-v1/data/pairs.json --max_pairs 1 --n_conditions 2 \
    --plans_per_condition 6 --min_failure_rate 0 --min_plans 1 --n_bootstrap 20 \
    --out_path $R/runs/check_install/patching
echo "check_install done"
