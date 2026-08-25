# -*- coding: utf-8 -*-
"""
03时空融合 - net1专用运行脚本

功能：
- Sentinel-2自融合（S10 + S20 → 融合结果）
- 不需要前处理，直接使用02数据预处理的输出

使用方式：
    python run_net1.py
"""
import os
import sys
import subprocess
import argparse
from pathlib import Path

# 添加当前目录到路径
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    S10_INPUT_DIR, S20_INPUT_DIR,
    OUTPUT_BASE
)


def run_net1_direct() -> bool:
    """直接运行net1（通过subprocess调用）"""
    print("=" * 80)
    print("net1 - Sentinel-2自融合推理")
    print("=" * 80)

    # 检查输入数据
    if not os.path.exists(S10_INPUT_DIR):
        print(f"错误：S10目录不存在：{S10_INPUT_DIR}")
        return False
    if not os.path.exists(S20_INPUT_DIR):
        print(f"错误：S20目录不存在：{S20_INPUT_DIR}")
        return False

    # 切换到net1目录运行
    original_dir = os.getcwd()
    net1_dir = os.path.join(os.path.dirname(__file__), "net1")
    test_script = os.path.join(net1_dir, "test_net1_file.py")

    if not os.path.exists(test_script):
        print(f"错误：net1测试脚本不存在：{test_script}")
        return False

    try:
        os.chdir(net1_dir)

        # 构建参数
        result_dir = os.path.join(OUTPUT_BASE, "S10")
        os.makedirs(result_dir, exist_ok=True)

        print(f"参数：")
        print(f"  HR数据目录：{S10_INPUT_DIR}")
        print(f"  LR数据目录：{S20_INPUT_DIR}")
        print(f"  结果目录：{result_dir}")
        print(f"  模型目录：{os.path.join(net1_dir, 'checkpoint', 'net1_v1')}")

        # 使用subprocess调用
        cmd = [
            sys.executable, test_script,
            "--s2_hr_data_dir", S10_INPUT_DIR,
            "--s2_lr_data_dir", S20_INPUT_DIR,
            "--net1_result_dir", result_dir,
            "--model", os.path.join(net1_dir, "checkpoint", "net1_v1")
        ]

        print(f"\n运行命令...")
        result = subprocess.run(cmd, check=True)
        print(f"\n✓ net1推理完成！")
        return True

    except Exception as e:
        print(f"\n✗ net1运行失败：{str(e)}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        os.chdir(original_dir)


def main():
    parser = argparse.ArgumentParser(description='net1 - Sentinel-2自融合推理')

    print("=" * 80)
    print("03时空融合 - net1专用")
    print("=" * 80)
    print(f"输入基础路径：{os.path.dirname(S10_INPUT_DIR)}")
    print(f"输出基础路径：{OUTPUT_BASE}")

    success = run_net1_direct()

    print(f"\n{'=' * 80}")
    if success:
        print("✓ net1处理完成！")
    else:
        print("✗ net1处理失败！")
    print("=" * 80)


if __name__ == "__main__":
    main()
