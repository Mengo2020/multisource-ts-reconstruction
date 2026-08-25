# -*- coding: utf-8 -*-
"""
02_reconstruction 一键启动器：按序完成移云清洗、逐年谐波重建并导出 tif。

用法：
    python run.py

注意：
    - 05（对抗不规则观测）/ 06（断点检测）为高级扩展分支，如需启用请单独运行。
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
    run("时间序列重建（移云）", "03_remove_cloud.py")
    run("时间序列重建（高性能）", "04_reconstruct_harmonic.py")
    run("生成 tif", "13_export_tif.py")
    print("\n02_reconstruction 全部完成。")
