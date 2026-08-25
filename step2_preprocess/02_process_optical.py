# -*- coding: utf-8 -*-
"""
02数据预处理 - 2. 处理光学影像（重构版）
核心改变：
- 直接从01数据下载的原始影像读取处理
- 可以与mask协同处理
- 按需输出最终文件（可选保存）
"""
import os
import sys
import numpy as np
import rasterio
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    S10_INPUT, S20_INPUT, L30_INPUT, L15_INPUT,
    S10_OUTPUT, S20_OUTPUT, L30_OUTPUT, L15_OUTPUT,
    ROI_BBOX_UTM, TARGET_EPSG,
    MIN_REFLECTANCE, MAX_REFLECTANCE
)
from utils import (
    get_files_by_date,
    load_raw_and_process,
    clean_outliers
)


def process_single_optical_raw(
    raw_path: str,
    output_path: str,
    save_result: bool = True
):
    """
    处理原始光学影像：直接加载 → 处理 → 保存（可选）
    返回：(data, profile, error)
    """
    # 如果已有结果，直接跳过
    if save_result and os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
        with rasterio.open(output_path) as src:
            data = src.read()
            profile = src.profile.copy()
        return data, profile, None

    # 处理函数
    def process_func(data, **kwargs):
        data = clean_outliers(data, MIN_REFLECTANCE, MAX_REFLECTANCE)
        return data

    data, profile, err = load_raw_and_process(
        raw_path,
        ROI_BBOX_UTM,
        process_func=process_func
    )
    if data is None:
        return None, None, err

    # 更新profile
    profile.update(dtype="float32", nodata=0.0, compress="deflate", zlevel=6)
    if TARGET_EPSG:
        profile.update(crs=TARGET_EPSG)

    # 保存（可选）
    if save_result:
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(data)

    return data, profile, None


def process_S10(save_result: bool = True):
    """处理 Sentinel-2 10m 数据"""
    print("=" * 80)
    print("处理 S10 (Sentinel-2 10m)")
    print("=" * 80)

    files = get_files_by_date(S10_INPUT)
    if not files:
        print(f"  [WARN] {S10_INPUT} 下没有找到文件")
        return

    success_count = 0
    for date_str, raw_path in tqdm(sorted(files.items()), desc="S10 处理"):
        output_path = os.path.join(S10_OUTPUT, f"{date_str}.tif")
        try:
            data, profile, err = process_single_optical_raw(
                raw_path, output_path, save_result
            )
            if err is None:
                success_count += 1
            else:
                print(f"  [WARN] {date_str}: {err}")
        except Exception as e:
            print(f"  [FAIL] {date_str}: {e}")

    print(f"\n完成: {success_count}/{len(files)}\n")


def process_S20(save_result: bool = True):
    """处理 Sentinel-2 20m 数据"""
    print("=" * 80)
    print("处理 S20 (Sentinel-2 20m)")
    print("=" * 80)

    files = get_files_by_date(S20_INPUT)
    if not files:
        print(f"  [WARN] {S20_INPUT} 下没有找到文件")
        return

    success_count = 0
    for date_str, raw_path in tqdm(sorted(files.items()), desc="S20 处理"):
        output_path = os.path.join(S20_OUTPUT, f"{date_str}.tif")
        try:
            data, profile, err = process_single_optical_raw(
                raw_path, output_path, save_result
            )
            if err is None:
                success_count += 1
            else:
                print(f"  [WARN] {date_str}: {err}")
        except Exception as e:
            print(f"  [FAIL] {date_str}: {e}")

    print(f"\n完成: {success_count}/{len(files)}\n")


def process_L30(save_result: bool = True):
    """处理 Landsat 8 30m 数据"""
    print("=" * 80)
    print("处理 L30 (Landsat 8 30m)")
    print("=" * 80)

    files = get_files_by_date(L30_INPUT)
    if not files:
        print(f"  [WARN] {L30_INPUT} 下没有找到文件")
        return

    success_count = 0
    for date_str, raw_path in tqdm(sorted(files.items()), desc="L30 处理"):
        output_path = os.path.join(L30_OUTPUT, f"{date_str}.tif")
        try:
            data, profile, err = process_single_optical_raw(
                raw_path, output_path, save_result
            )
            if err is None:
                success_count += 1
            else:
                print(f"  [WARN] {date_str}: {err}")
        except Exception as e:
            print(f"  [FAIL] {date_str}: {e}")

    print(f"\n完成: {success_count}/{len(files)}\n")


def process_L15(save_result: bool = True):
    """处理 Landsat 8 15m 全色波段数据"""
    print("=" * 80)
    print("处理 L15 (Landsat 8 15m 全色)")
    print("=" * 80)

    files = get_files_by_date(L15_INPUT)
    if not files:
        print(f"  [WARN] {L15_INPUT} 下没有找到文件")
        return

    success_count = 0
    for date_str, raw_path in tqdm(sorted(files.items()), desc="L15 处理"):
        output_path = os.path.join(L15_OUTPUT, f"{date_str}.tif")
        try:
            data, profile, err = process_single_optical_raw(
                raw_path, output_path, save_result
            )
            if err is None:
                success_count += 1
            else:
                print(f"  [WARN] {date_str}: {err}")
        except Exception as e:
            print(f"  [FAIL] {date_str}: {e}")

    print(f"\n完成: {success_count}/{len(files)}\n")


def main():
    print("开始处理光学影像（从原始影像读取）...\n")
    print("提示：save_result=True 会保存预处理文件，False 仅处理不保存\n")
    process_S10(save_result=True)
    process_S20(save_result=True)
    process_L30(save_result=True)
    process_L15(save_result=True)
    print("=" * 80)
    print("所有光学影像处理完成")
    print("=" * 80)


if __name__ == "__main__":
    main()
