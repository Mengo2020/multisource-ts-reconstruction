# -*- coding: utf-8 -*-
"""
06_write_landsat.py

扫描 Landsat 影像目录，获取 Landsat 日期列表，
在 Zarr 中标记 sensor_1d：0=Sentinel, 1=Landsat

依赖：
    pip install zarr numpy pandas
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import LS_DIR, ZARR_PATH  # noqa: E402


def parse_date_from_name(name: str) -> str:
    """从文件名提取 yyyyMMdd"""
    m = re.search(r"(20\d{2})(\d{2})(\d{2})", name)
    if m:
        return "".join(m.groups())
    raise ValueError(f"Cannot parse date from filename: {name}")


def main():
    # ========== 1. 扫描 Landsat 目录 ==========
    print("=" * 60)
    print("扫描 Landsat 目录...")
    tif_files = sorted(Path(LS_DIR).glob("*.tif"))
    if not tif_files:
        tif_files = sorted(Path(LS_DIR).glob("*.tiff"))

    landsat_dates = set()
    for fp in tif_files:
        try:
            landsat_dates.add(parse_date_from_name(fp.name))
        except ValueError:
            continue

    print(f"  Landsat 影像数: {len(tif_files)}")
    print(f"  Landsat 日期数: {len(landsat_dates)}")

    # ========== 2. 读取 Zarr 时间轴 ==========
    print(f"\n打开 Zarr: {ZARR_PATH}")
    root = zarr.open_group(ZARR_PATH, mode="a")

    time_ns = root["time_ns"][:]
    dates = pd.to_datetime(time_ns, unit="ns").strftime("%Y%m%d").to_numpy()
    T = len(dates)

    print(f"  Zarr 时间点数: {T}")

    # ========== 3. 标记传感器来源 ==========
    sensor = np.where(np.isin(dates, list(landsat_dates)), 1, 0).astype(np.uint8)

    landsat_count = int(np.sum(sensor == 1))
    s2_count = T - landsat_count
    print(f"  Sentinel: {s2_count}")
    print(f"  Landsat:  {landsat_count}")

    # ========== 4. 写入 Zarr ==========
    if "sensor_1d" in root:
        print("  删除已有 sensor_1d")
        del root["sensor_1d"]

    root.create_array(
        "sensor_1d",
        shape=(T,),
        chunks=(min(T, 1024),),
        dtype="uint8",
        fill_value=0,
    )[:] = sensor

    root["sensor_1d"].attrs.update({
        "description": "0=Sentinel-2, 1=Landsat series",
    })

    # ========== 5. 验证 ==========
    print(f"\n预览前 20 个:")
    for i in range(min(20, T)):
        print(f"  {dates[i]}  {'Landsat' if sensor[i] else 'Sentinel'}")

    print(f"\n✅ Landsat 标记写入完成!")


if __name__ == "__main__":
    main()