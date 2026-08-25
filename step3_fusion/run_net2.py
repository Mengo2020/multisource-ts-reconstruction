# -*- coding: utf-8 -*-
"""
03时空融合 - net2专用运行脚本

功能：
- 前处理：
  1. 生成Sentinel-2季度中值参考影像
  2. Landsat影像地理配准与重采样
- net2推理：Landsat-Sentinel融合

使用方式：
    python run_net2.py                    # 运行完整流程（前处理+net2）
    python run_net2.py --stage preprocess  # 仅运行前处理
    python run_net2.py --stage net2        # 仅运行net2
"""
import os
import sys
import subprocess
import argparse
from pathlib import Path

# 添加当前目录到路径
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    INPUT_BASE, OUTPUT_BASE
)


def run_script(script_path: str, description: str) -> bool:
    """运行Python脚本"""
    print(f"\n{'=' * 80}")
    print(f"阶段：{description}")
    print(f"脚本：{script_path}")
    print(f"{'=' * 80}\n")

    if not os.path.exists(script_path):
        print(f"错误：脚本不存在：{script_path}")
        return False

    try:
        result = subprocess.run(
            [sys.executable, script_path],
            cwd=os.path.dirname(script_path),
            check=True
        )
        print(f"\n✓ {description} 完成！")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ {description} 失败：{str(e)}")
        return False


def run_net2_inference(output_dir: str) -> bool:
    """运行net2推理"""
    print(f"\n{'=' * 80}")
    print(f"阶段：net2 - Landsat-Sentinel融合推理")
    print(f"{'=' * 80}\n")

    net2_dir = os.path.join(os.path.dirname(__file__), "net2")
    infer_script = os.path.join(net2_dir, "infer_fusion.py")

    if not os.path.exists(infer_script):
        print(f"错误：net2推理脚本不存在：{infer_script}")
        return False

    try:
        os.chdir(net2_dir)

        print(f"参数：")
        print(f"  配置文件：config/sr_diffusion_infer_x4.json")
        print(f"  输出目录：{output_dir}")

        cmd = [
            sys.executable, infer_script,
            "-c", "config/sr_diffusion_infer_x4.json",
            "-p", "val",
            "-o", output_dir
        ]

        print(f"\n运行命令...")
        result = subprocess.run(cmd, check=True)
        print(f"\n✓ net2推理完成！")
        return True

    except Exception as e:
        print(f"\n✗ net2运行失败：{str(e)}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        os.chdir(os.path.dirname(__file__))


def main():
    parser = argparse.ArgumentParser(description='net2 - Landsat-Sentinel融合')
    parser.add_argument(
        '--stage',
        choices=['all', 'preprocess', 'net2'],
        default='all',
        help='运行阶段：all=全部，preprocess=仅前处理，net2=仅net2推理'
    )

    args = parser.parse_args()

    print("=" * 80)
    print("03时空融合 - net2专用")
    print("=" * 80)
    print(f"运行阶段：{args.stage}")
    print(f"输入基础路径：{INPUT_BASE}")
    print(f"输出基础路径：{OUTPUT_BASE}")

    # 获取脚本路径
    base_dir = os.path.dirname(__file__)
    script_quarterly = os.path.join(base_dir, "net2_preprocess", "03_quarterly_median.py")
    script_resample = os.path.join(base_dir, "net2_preprocess", "02_resample.py")

    # net2输出目录
    L10_DIR = os.path.join(OUTPUT_BASE, "L10")

    success = True

    if args.stage in ['all', 'preprocess']:
        # 阶段1：生成季度中值参考
        if not run_script(script_quarterly, "生成Sentinel-2季度中值参考"):
            success = False
        # 阶段2：Landsat重采样
        elif not run_script(script_resample, "Landsat影像重采样"):
            success = False

    if args.stage in ['all', 'net2']:
        # 阶段3：net2推理
        if success:
            if not run_net2_inference(L10_DIR):
                success = False
        else:
            print("\n✗ 前处理失败，跳过net2推理")

    print(f"\n{'=' * 80}")
    if success:
        print("✓ net2处理完成！")
    else:
        print("✗ net2处理部分失败！")
    print("=" * 80)


if __name__ == "__main__":
    main()
