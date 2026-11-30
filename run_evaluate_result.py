from pathlib import Path
import os
import subprocess
import sys

# os.environ["TRAIL_NAME"] = "detect"
os.environ["TRAIL_NAME"] = "logivul_ds"
# baseline  detect

trail_name = os.environ["TRAIL_NAME"]

input_dir = Path("output") / trail_name

input_files = [
    file.name
    for file in input_dir.iterdir()
    if file.is_file()
]

subprocess.run([
    sys.executable,
    "evaluate/evaluate_result.py",
    "--input_files",
    *input_files,
])
