#!/bin/bash
# [NEW] Fetch diffuser at the commit this project was built on, apply the two-line
# Python 3.11 patch, and link the environment script and the shipped planner checkpoint.
# Run once from the repo root:  bash setup/install.sh
set -euo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd $R
if [ ! -d diffuser ]; then
    git clone -b maze2d https://github.com/jannerm/diffuser.git diffuser
    git -C diffuser checkout 13b4d404bdbd9d0d74c08d5a51ee39f84e765830
    git -C diffuser apply ../setup/diffuser_py311.patch
fi
ln -sf ../setup/activate_env.sh diffuser/activate_env.sh
## the trained maze2d-large planner (H384, T256, step 1,960,000), where diffuser looks for it
mkdir -p diffuser/logs
ln -sfn ../../checkpoints/planner/maze2d-large-v1 diffuser/logs/maze2d-large-v1
mkdir -p logs runs
echo "installed: diffuser at 13b4d40 (+ setup/diffuser_py311.patch). Next: bash setup/build_env.sh (or sbatch it)"
