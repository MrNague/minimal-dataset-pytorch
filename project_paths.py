"""Locations used by the benchmark, experiment and training scripts.

Override them with environment variables; see "Running the scripts" in the
README. This file is not part of the published package.
"""

import os
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parent)

DATA_ROOT = os.environ.get("MDP_DATA_ROOT", f"{REPO_ROOT}/data")
OUTPUT_ROOT = os.environ.get("MDP_OUTPUT_ROOT", f"{REPO_ROOT}/outputs")
IMAGENET_DIR = os.environ.get("MDP_IMAGENET_DIR", f"{DATA_ROOT}/imagenet")
