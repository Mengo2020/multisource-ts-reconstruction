# -*- coding: utf-8 -*-
"""
step5_reconstruct 一键启动器：先写入 Zarr，再时间序列重建。

用法：
    python run.py                        # 写入数据 + 时间序列重建
    python 01_write_data/run.py          # 只写入数据
    python 02_reconstruction/run.py      # 只时间序列重建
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
    run("写入数据（01_write_data）", "01_write_data", "run.py")
    run("时间序列重建（02_reconstruction）", "02_reconstruction", "run.py")
    print("\nstep5_reconstruct 全部完成。")
