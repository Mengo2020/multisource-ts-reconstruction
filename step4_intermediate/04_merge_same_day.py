# -*- coding: utf-8 -*-
"""
数据中间处理 - 3. 同一日影像匹配与时间序列合成

按日期匹配Landsat和Sentinel影像，优先选取Sentinel。
将处理后的影像合并到同一文件夹，组成时间序列。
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
    CLOUD_FREE_DIR,
    FINAL_DIR,
    NODATA
)


def get_cloud_free_files(directory):
    """获取CLOUD_FREE_DIR下的文件，按日期和类型分类"""
    sentinel = {}  # {date_str: path}
    landsat = {}   # {date_str: path}

    if not os.path.exists(directory):
        return sentinel, landsat

    for fname in os.listdir(directory):
        if not fname.endswith('.tif'):
            continue
        m = re.search(r'(\d{8})', fname)
        if not m:
            continue
        date_str = m.group(1)
        path = os.path.join(directory, fname)

        if fname.startswith('S10_'):
            sentinel[date_str] = path
        elif fname.startswith('L10_'):
            landsat[date_str] = path

    return sentinel, landsat


def main():
    print("=" * 80)
    print("同一日影像匹配与时间序列合成")
    print("=" * 80)

    # 1. 获取去云后的影像
    sentinel, landsat = get_cloud_free_files(CLOUD_FREE_DIR)
    print(f"\n检测到去云影像:")
    print(f"  Sentinel: {len(sentinel)} 景")
    print(f"  Landsat:  {len(landsat)} 景")

    if not sentinel and not landsat:
        print("[ERROR] 无影像可用，请先运行03_remove_cloud.py")
        return

    # 2. 按日期匹配，优先选取Sentinel
    all_dates = sorted(set(sentinel.keys()) | set(landsat.keys()))
    print(f"\n时间序列共 {len(all_dates)} 个日期\n")

    priority_sentinel = 0
    priority_landsat = 0

    for date_str in tqdm(all_dates, desc="  合并时间序列"):
        output_path = os.path.join(FINAL_DIR, f"{date_str}.tif")

        if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
            # 统计已存在的文件
            if date_str in sentinel:
                priority_sentinel += 1
            else:
                priority_landsat += 1
            continue

        # 优先选取Sentinel
        if date_str in sentinel:
            src_path = sentinel[date_str]
            priority_sentinel += 1
        elif date_str in landsat:
            src_path = landsat[date_str]
            priority_landsat += 1
        else:
            continue

        # 复制（或读取后写入，确保格式一致）
        try:
            with rasterio.open(src_path) as src:
                data = src.read()
                profile = src.profile.copy()

            profile.update(compress='deflate', dtype='float32', nodata=NODATA)

            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(data)
        except Exception as e:
            print(f"  [FAIL] {date_str}: {e}")

    print(f"\n{'=' * 80}")
    print(f"时间序列合成完成！")
    print(f"  Sentinel优先: {priority_sentinel} 景")
    print(f"  Landsat补充:  {priority_landsat} 景")
    print(f"  总计:         {priority_sentinel + priority_landsat} 景")
    print(f"  输出目录: {FINAL_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()