# [NEW] Source this before running anything (install.sh links it as diffuser/activate_env.sh).
R=${DIFFUSER_LENS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}
export MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}:$MUJOCO_PY_MUJOCO_PATH/bin
export D4RL_DATASET_DIR=${D4RL_DATASET_DIR:-$HOME/d4rl_datasets}
export D4RL_SUPPRESS_IMPORT_ERROR=1
# diffuser's scripts import `config.maze2d` from the diffuser root
export PYTHONPATH=$R/diffuser:${PYTHONPATH:-}
source $R/diffuser/.imitation_env/bin/activate
