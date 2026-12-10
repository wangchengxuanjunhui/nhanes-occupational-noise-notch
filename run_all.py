"""Run the analysis pipeline in order.

Place NHANES XPT files in data/ and create output/ before running.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "02_build.py",
    "11_svy.py",
    "12_figures_tables.py",
    "13_sensitivity.py",
    "14_final_numbers.py",
    "26_boot.py",
    "39_deepen.py",
    "40_joint.py",
    "62_robustness.py",
    "63_mi.py",
    "78_bias.py",
    "85_audio_qc.py",
    "86_selection.py",
    "98_extra.py",
    "99_mi_design.py",
    "100_ipw.py",
    "101_s5.py",
]

for name in SCRIPTS:
    path = ROOT / "code" / name
    print(f"running {name}")
    subprocess.run([sys.executable, str(path)], check=True)
print("done")
