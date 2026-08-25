# -*- coding: utf-8 -*-
"""
step3_fusion 一键启动器：按序运行 net1 / net2 时空融合。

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
    run("net1 融合（S2 月度合成）", "run_net1.py")
    run("net2 融合（Landsat 超分）", "run_net2.py")
    print("\nstep3_fusion 全部完成。")
