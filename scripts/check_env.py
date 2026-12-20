"""Task 1: confirm GPUs and print package versions."""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sma.train_utils import env_report  # noqa: E402

try:
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
except FileNotFoundError:
    print("nvidia-smi not found")
info = env_report()
print(json.dumps(info, indent=2))
if info["n_gpus"] < 2:
    print("WARNING: expected 2 x T4 (Kaggle 'GPU T4 x2' accelerator)")
