# -*- coding: utf-8 -*-
"""
01_write_data 一键启动器：按序把 step4 时间序列写入 Zarr 总库。

用法：
    python run.py

注意：
    - get_tide_height.m 为 MATLAB 脚本，需先在 MATLAB 中运行生成
      tide_height_grid.csv，之后 04_write_tide.py 才有数据可写。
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
    run("生成格网", "01_create_grid.py")
    run("生成 zarr（优化版）", "03_build_zarr.py")
    run("写入潮高", "04_write_tide.py")
    run("写入土地类型", "05_write_landtype.py")
    run("写入 Landsat 数据", "06_write_landsat.py")
    run("验证 zarr 写入", "07_verify_zarr.py")
    print("\n01_write_data 全部完成。")