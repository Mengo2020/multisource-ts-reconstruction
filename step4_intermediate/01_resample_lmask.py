# -*- coding: utf-8 -*-
"""
数据中间处理 - 0. Landsat云掩膜重采样（30m → 10m）

L30_mask为30m分辨率，与L10（10m）尺寸不一致。
将每个像素3×3扩展，从30m重采样到10m，保持地理坐标对齐。
"""
import os
import sys
import re
import numpy as np
import rasterio
from rasterio.transform import Affine
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import L30_MASK_DIR, L30_MASK_10M_DIR


def resample_mask_30m_to_10m(input_path, output_path):
    """
    将30m云掩膜重采样到10m（每个像素3×3复制）
    mask是二值文件，使用最近邻插值，不影响mask值
    """
    with rasterio.open(input_path) as src:
        data = src.read(1)
        height, width = data.shape
        transform = src.transform
        crs = src.crs
        nodata = src.nodata

        # 每个像素3×3扩展
        resampled = np.repeat(np.repeat(data, 3, axis=0), 3, axis=1).astype(np.uint8)

        # 更新地理变换：像元尺寸从30m改为10m，左上角不变
        new_transform = Affine(10, transform.b, transform.c,
                               transform.d, -10, transform.f)

        meta = src.meta.copy()
        meta.update({
            'height': resampled.shape[0],
            'width': resampled.shape[1],
            'transform': new_transform,
            'dtype': np.uint8,
            'compress': 'lzw'
        })

        with rasterio.open(output_path, 'w', **meta) as dst:
            dst.write(resampled, 1)
            if nodata is not None:
                dst.nodata = nodata


def main():
    print("=" * 80)
    print("Landsat云掩膜重采样（30m → 10m）")
    print("=" * 80)
    print(f"输入: {L30_MASK_DIR}")
    print(f"输出: {L30_MASK_10M_DIR}")

    if not os.path.exists(L30_MASK_DIR):
        print(f"[ERROR] 输入目录不存在: {L30_MASK_DIR}")
        return

    os.makedirs(L30_MASK_10M_DIR, exist_ok=True)

    files = [f for f in os.listdir(L30_MASK_DIR) if f.endswith('.tif')]
    print(f"找到 {len(files)} 个掩膜文件")

    success = 0
    for fname in tqdm(files, desc="重采样"):
        input_path = os.path.join(L30_MASK_DIR, fname)
        output_path = os.path.join(L30_MASK_10M_DIR, fname)

        if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
            success += 1
            continue

        try:
            resample_mask_30m_to_10m(input_path, output_path)
            success += 1
        except Exception as e:
            print(f"\n  [FAIL] {fname}: {e}")

    print(f"\n完成: {success}/{len(files)}")
    print(f"输出目录: {L30_MASK_10M_DIR}")


if __name__ == "__main__":
    main()