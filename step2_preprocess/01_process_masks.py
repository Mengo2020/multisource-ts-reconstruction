# -*- coding: utf-8 -*-
"""
02数据预处理 - 1. 处理云掩膜（重构版）
核心改变：
- 直接从01数据下载的原始影像读取
- 不再依赖已预处理的光学影像
- 处理顺序：先处理所有mask
"""
import os
import sys
import numpy as np
import rasterio
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    S2_MASK_INPUT, L30_MASK_INPUT,
    S10_INPUT, L30_INPUT,
    S2_MASK_OUTPUT, L30_MASK_OUTPUT,
    ROI_BBOX_UTM,
    MASK_DILATION_PIXELS
)
from utils import (
    get_files_by_date,
    create_nodata_mask_from_raw,
    dilate_mask,
    save_mask,
    load_raw_and_process
)


def process_single_mask(
    raw_mask_path: str,
    raw_optical_path: str,
    output_path: str,
    dilate_pixels: int = 0
):
    """
    处理单个云掩膜（直接从原始影像读取）
    """
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
        return True

    # 1. 读取原始云掩膜（直接裁剪ROI）
    cloud_mask, _, cloud_err = load_raw_and_process(raw_mask_path, ROI_BBOX_UTM)
    if cloud_mask is None:
        print(f"  [WARN] 云掩膜读取失败: {cloud_err}")
        return False

    # 确保是单波段uint8
    if cloud_mask.ndim == 3:
        cloud_mask = cloud_mask[0].astype(np.uint8)
    else:
        cloud_mask = cloud_mask.astype(np.uint8)

    # 2. 从原始光学影像生成 nodata 掩膜
    nodata_mask = create_nodata_mask_from_raw(raw_optical_path, ROI_BBOX_UTM)
    if nodata_mask is None:
        final_mask = cloud_mask
    else:
        final_mask = cloud_mask.copy()
        # 云掩膜有效但nodata无效的 → 设为无效
        cloud_valid_but_nodata_invalid = (cloud_mask == 1) & (nodata_mask == 0)
        final_mask[cloud_valid_but_nodata_invalid] = 0

    # 3. 掩膜扩张
    if dilate_pixels > 0:
        final_mask = dilate_mask(final_mask, dilate_pixels)

    # 4. 保存（使用原始光学影像作为参考）
    success = save_mask(final_mask, output_path, raw_optical_path, ROI_BBOX_UTM)
    return success


def process_S2_mask():
    """处理 Sentinel-2 云掩膜"""
    print("=" * 80)
    print("处理 S2_mask (Sentinel-2 云掩膜)")
    print("=" * 80)

    # 从原始目录读取
    mask_files = get_files_by_date(S2_MASK_INPUT)
    optical_files = get_files_by_date(S10_INPUT)

    common_dates = sorted(set(mask_files.keys()) & set(optical_files.keys()))
    if not common_dates:
        print(f"  [WARN] 没有匹配的日期")
        return

    success_count = 0
    for date_str in tqdm(common_dates, desc="S2_mask 处理"):
        input_path = mask_files[date_str]
        optical_path = optical_files[date_str]
        output_path = os.path.join(S2_MASK_OUTPUT, f"{date_str}.tif")
        try:
            if process_single_mask(input_path, optical_path, output_path, MASK_DILATION_PIXELS):
                success_count += 1
        except Exception as e:
            print(f"  [FAIL] {date_str}: {e}")

    print(f"\n完成: {success_count}/{len(common_dates)}\n")


def process_L30_mask():
    """处理 Landsat 8 云掩膜"""
    print("=" * 80)
    print("处理 L30_mask (Landsat 8 云掩膜)")
    print("=" * 80)

    mask_files = get_files_by_date(L30_MASK_INPUT)
    optical_files = get_files_by_date(L30_INPUT)

    common_dates = sorted(set(mask_files.keys()) & set(optical_files.keys()))
    if not common_dates:
        print(f"  [WARN] 没有匹配的日期")
        return

    success_count = 0
    for date_str in tqdm(common_dates, desc="L30_mask 处理"):
        input_path = mask_files[date_str]
        optical_path = optical_files[date_str]
        output_path = os.path.join(L30_MASK_OUTPUT, f"{date_str}.tif")
        try:
            if process_single_mask(input_path, optical_path, output_path, MASK_DILATION_PIXELS):
                success_count += 1
        except Exception as e:
            print(f"  [FAIL] {date_str}: {e}")

    print(f"\n完成: {success_count}/{len(common_dates)}\n")


def main():
    print("开始处理云掩膜（从原始影像读取）...\n")
    process_S2_mask()
    process_L30_mask()
    print("=" * 80)
    print("所有云掩膜处理完成")
    print("=" * 80)


if __name__ == "__main__":
    main()
