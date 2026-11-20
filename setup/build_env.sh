#!/bin/bash
#SBATCH --job-name=build_env
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# [NEW] Builds diffuser/.imitation_env for diffuser's maze2d branch on Python 3.11.
# Run from the repo root after setup/install.sh:  sbatch setup/build_env.sh  (or bash)
set -euo pipefail
R=${DIFFUSER_LENS_ROOT:-$(pwd)}
REPO=$R/diffuser
ENV=$REPO/.imitation_env
# needs python3.11 and a C compiler on PATH (mujoco-py compiles on first import)

# MuJoCo 2.1.0 binaries for mujoco-py 2.1 (no license key needed)
if [ ! -d "$HOME/.mujoco/mujoco210" ]; then
    mkdir -p $HOME/.mujoco
    curl -sSL https://github.com/deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz \
        | tar -xz -C $HOME/.mujoco
fi
mkdir -p ${D4RL_DATASET_DIR:-$HOME/d4rl_datasets}

rm -rf $ENV
python3.11 -m venv $ENV
source $R/setup/activate_env.sh
pip install --upgrade pip
pip install torch
# numpy<2 and cython<3: mujoco-py's C extension does not build against newer ones
pip install "numpy<2" "cython<3" scipy matplotlib einops imageio h5py tqdm termcolor click \
    gitpython ipython typed-argument-parser scikit-video six "gdown>=4.6.0" \
    webdataset wandb scikit-learn
# gym 0.23.1 is the last gym whose MuJoCo envs still run on mujoco-py, which d4rl's maze2d needs
pip install "gym==0.23.1" "mujoco-py>=2.1,<2.2"
# d4rl / mjrl pull old pins; maze2d needs only what is installed above
pip install --no-deps \
    "git+https://github.com/Farama-Foundation/d4rl@f2a05c0d66722499bf8031b094d9af3aea7c372b#egg=d4rl" \
    "git+https://github.com/aravindr93/mjrl@master#egg=mjrl"
cd $REPO && pip install --no-deps -e .

python -c "import mujoco_py; print('mujoco_py ok')"
python -c "
import gym, d4rl
import d4rl.pointmaze  # d4rl swallows import errors; this raises them
env = gym.make('maze2d-large-v1'); env.reset()
print('maze2d ok, dataset size', len(env.get_dataset()['observations']))
"
python -c "import diffuser.utils, diffuser.datasets, diffuser.models; print('diffuser imports ok')"
echo "build done"
