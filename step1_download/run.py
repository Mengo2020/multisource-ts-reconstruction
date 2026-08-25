# -*- coding: utf-8 -*-
"""
step1_download 一键启动器：按序自动完成数据下载。

用法：
    python run.py

依赖：CDSE 账号（config.py 从 .env 读取）、GEE 认证（下载 Landsat 时）。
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
    run("下载 Sentinel-2 L2A", "download_s2.py", args=["--res", "all"])
    run("下载 Sentinel-2 云掩膜", "download_s2_mask.py")
    run("下载 Landsat 8/9", "download_l89.py")
    run("下载 Landsat 云掩膜", "download_l89_mask.py")
    print("\nstep1_download 全部完成。")
