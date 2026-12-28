# Sourced by the SLURM launchers. Every value can be overridden beforehand.
export MDP_DATA_ROOT="${MDP_DATA_ROOT:-/fscratch/$USER}"
export MDP_OUTPUT_ROOT="${MDP_OUTPUT_ROOT:-/netscratch/$USER}"
export MDP_IMAGENET_DIR="${MDP_IMAGENET_DIR:-/ds-sds/images/imagenet}"

source "${MDP_VENV:-$HOME/venv/torch_env}/bin/activate"
