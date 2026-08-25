# -*- coding: utf-8 -*-
"""
step4_intermediate 一键启动器：按序完成配准 / 去云 / 合并。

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
    run("Landsat 掩膜重采样", "01_resample_lmask.py")
    run("计算配准偏移量", "02_estimate_shift.py")
    run("去云", "03_remove_cloud.py")
    run("同一日影像合并", "04_merge_same_day.py")
    print("\nstep4_intermediate 全部完成。")
