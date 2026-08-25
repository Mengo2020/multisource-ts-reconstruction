# -*- coding: utf-8 -*-
"""
step2_preprocess 一键启动器：按序自动完成预处理。

用法：
    python run.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(label, *relpath, args=()):
    script = HERE.joinpath(*relpath)
    cmd = [sys.executable, str(script), *args]
    print(f"\n{'=' * 60}\n== {label}: {script.name}\n{'=' * 60}")
    subprocess.run(cmd, cwd=str(script.parent), check=True)


if __name__ == "__main__":
    run("计算 ROI 交集", "00_calculate_roi.py")
    run("处理云掩膜", "01_process_masks.py")
    run("处理光学影像", "02_process_optical.py")
    print("\nstep2_preprocess 全部完成。")
