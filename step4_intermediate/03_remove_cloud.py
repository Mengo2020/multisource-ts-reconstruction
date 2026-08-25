# -*- coding: utf-8 -*-
"""
数据中间处理 - 2. 云掩膜去云处理

利用mask影像去除云影像素，mask=1(有效)保留，mask=0(云)设为NODATA。
"""
import os
import sys
import re
import warnings
import numpy as np
import rasterio
from tqdm import tqdm

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    S10_DIR, L10_DIR,
    S2_MASK_DIR, L30_MASK_10M_DIR,
    REGISTERED_L10_DIR,
    CLOUD_FREE_DIR,
    NODATA
)


def get_files_by_date(directory):
    """获取目录下所有tif文件，按日期索引"""
    files = {}
    if not os.path.exists(directory):
        return files
    for fname in os.listdir(directory):
        if fname.endswith('.tif'):
            m = re.search(r'(\d{8})', fname)
            if m:
                files[m.group(1)] = os.path.join(directory, fname)
    return files


def apply_mask_to_image(image_path, mask_path, output_path, nodata=NODATA):
    """
    对单张影像应用云掩膜
    mask=1(有效) → 保留原值
    mask=0(云) → 设为nodata
    """
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
        return True

    try:
        with rasterio.open(mask_path) as mask_ds:
            mask = mask_ds.read(1)
            valid = (mask == 1)

        with rasterio.open(image_path) as src_ds:
            # 检查尺寸是否一致
            if src_ds.height != mask.shape[0] or src_ds.width != mask.shape[1]:
                print(f"  [WARN] 尺寸不匹配: {os.path.basename(image_path)}, 跳过")
                return False

            data = src_ds.read(out_dtype=np.float32)
            profile = src_ds.profile.copy()

            # 将mask=0的位置设为nodata
            data[:, ~valid] = nodata

        profile.update(dtype='float32', nodata=nodata, compress='deflate')

        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(data)

        return True

    except Exception as e:
        print(f"  [FAIL] {os.path.basename(image_path)}: {e}")
        return False


def process_sentinel():
    """处理Sentinel影像去云"""
    print("\n" + "=" * 80)
    print("Sentinel 去云 (S10 + S2_mask)")
    print("=" * 80)

    images = get_files_by_date(S10_DIR)
    masks = get_files_by_date(S2_MASK_DIR)
    common = sorted(set(images.keys()) & set(masks.keys()))

    if not common:
        print("  [WARN] 无匹配的S10和S2_mask对")
        return 0

    success = 0
    for date_str in tqdm(common, desc="  S10去云"):
        out = os.path.join(CLOUD_FREE_DIR, f"S10_{date_str}.tif")
        if apply_mask_to_image(images[date_str], masks[date_str], out):
            success += 1

    print(f"  S10去云完成: {success}/{len(common)}")
    return success


def process_landsat():
    """处理Landsat影像去云（使用配准后的L10 + L30_mask）"""
    print("\n" + "=" * 80)
    print("Landsat 去云 (L10_registered + L30_mask)")
    print("=" * 80)

    # 先检查配准后的L10，若无则用原始L10
    l10_dir = REGISTERED_L10_DIR if os.path.exists(REGISTERED_L10_DIR) and os.listdir(REGISTERED_L10_DIR) else L10_DIR
    if l10_dir != REGISTERED_L10_DIR:
        print(f"  [INFO] 未找到配准后影像，使用原始{L10_DIR}")

    images = get_files_by_date(l10_dir)
    masks = get_files_by_date(L30_MASK_10M_DIR)
    common = sorted(set(images.keys()) & set(masks.keys()))

    if not common:
        print("  [WARN] 无匹配的L10和L30_mask对")
        return 0

    success = 0
    for date_str in tqdm(common, desc="  L10去云"):
        out = os.path.join(CLOUD_FREE_DIR, f"L10_{date_str}.tif")
        if apply_mask_to_image(images[date_str], masks[date_str], out):
            success += 1

    print(f"  L10去云完成: {success}/{len(common)}")
    return success


def main():
    print("=" * 80)
    print("云掩膜去云处理")
    print("=" * 80)
    print(f"输出: {CLOUD_FREE_DIR}")

    s_ok = process_sentinel()
    l_ok = process_landsat()

    print(f"\n{'=' * 80}")
    print(f"去云完成！Sentinel: {s_ok}景, Landsat: {l_ok}景")
    print(f"输出目录: {CLOUD_FREE_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()