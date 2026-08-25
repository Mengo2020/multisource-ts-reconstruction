# -*- coding: utf-8 -*-
"""
按年份分别计算淹没频率，并写入:
    landtype_YYYY
    inundation_frequency_YYYY
    valid_obs_count_YYYY

注意：
- 不修改已有的 landtype
- 仅新增每年的结果变量
- 逐观测判水只使用 MNDWI，不使用 NIR
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ZARR_PATH  # noqa: E402


# =========================
# 参数
# =========================

# 判水阈值（只用 MNDWI）
MNDWI_THRESHOLD = 0.05

# 频率阈值
LAND_MAX_FREQ = 0.15
WATER_MIN_FREQ = 0.85

# 是否覆盖已有的年度结果数组
# True：每年都删除重建 landtype_YYYY / inundation_frequency_YYYY / valid_obs_count_YYYY，
#       确保旧结果不会残留影响新写入（推荐）
# False：若已存在则保留旧数组（仅覆盖内容）
OVERWRITE = True

# nodata
NODATA = -9999.0

# 行分块大小
ROW_BLOCK = 256

# 波段索引
# 0=swir2, 1=swir1, 2=nir, 3=r, 4=g, 5=b
IDX_SWIR1 = 1
IDX_G = 4


def ensure_array(root, name, shape, chunks, dtype, fill_value, overwrite=False):
    """
    若不存在则创建；
    若 overwrite=True 且已存在，则删除后重建。
    """
    if name in root:
        if overwrite:
            del root[name]
        else:
            return root[name]

    return root.create_array(
        name=name,
        shape=shape,
        chunks=chunks,
        dtype=dtype,
        fill_value=fill_value,
    )


def classify_landtype(freq, land_max, water_min):
    """
    分类编码：
        0 = 潮间带
        1 = 陆地
        2 = 永久水体
    无有效观测的像素（freq 为 NaN）默认陆地(1)。
    """
    H, W = freq.shape
    # 默认陆地（含无观测像素）
    lt = np.ones((H, W), dtype=np.uint8)

    # 有频率的像素按频率分类
    has_freq = np.isfinite(freq)
    lt[has_freq] = 0  # 潮间带
    lt[has_freq & (freq <= land_max)] = 1  # 陆地
    lt[has_freq & (freq >= water_min)] = 2  # 永久水体

    return lt


def main():
    zarr_path = Path(ZARR_PATH)
    if not zarr_path.exists():
        raise FileNotFoundError(f"Zarr not found: {zarr_path}")

    root = zarr.open_group(str(zarr_path), mode="a")

    for v in ["original", "time_ns"]:
        if v not in root:
            raise KeyError(f"Zarr 中缺少必要变量: {v}")

    original = root["original"]
    time_ns = root["time_ns"][:]

    if len(original.shape) != 4 or original.shape[1] != 6:
        raise ValueError(f"original shape 应为 (T,6,H,W)，当前为 {original.shape}")

    T, B, H, W = original.shape
    print(f"original shape = {original.shape}")

    times = pd.to_datetime(time_ns)
    year_arr = pd.DatetimeIndex(times).year.to_numpy()
    years = sorted(np.unique(year_arr).tolist())
    print("Detected years:", years)

    for year in years:
        print(f"\n========== Year {year} ==========")

        year_mask = (year_arr == year)
        year_tidx = np.where(year_mask)[0]

        if len(year_tidx) == 0:
            print(f"Year {year}: no observations, skipped.")
            continue

        print(f"Observations in {year}: {len(year_tidx)}")

        landtype_name = f"landtype_{year}"
        freq_name = f"inundation_frequency_{year}"
        valid_name = f"valid_obs_count_{year}"

        # 由顶部 OVERWRITE 控制：True 时删除重建，杜绝旧结果残留
        landtype_arr = ensure_array(
            root,
            landtype_name,
            shape=(H, W),
            chunks=(min(256, H), min(256, W)),
            dtype="uint8",
            fill_value=np.uint8(1),  # 默认陆地
            overwrite=OVERWRITE,
        )

        freq_arr = ensure_array(
            root,
            freq_name,
            shape=(H, W),
            chunks=(min(256, H), min(256, W)),
            dtype="float32",
            fill_value=np.float32(-1.0),
            overwrite=OVERWRITE,
        )

        valid_arr = ensure_array(
            root,
            valid_name,
            shape=(H, W),
            chunks=(min(256, H), min(256, W)),
            dtype="uint16",
            fill_value=np.uint16(0),
            overwrite=OVERWRITE,
        )

        water_count_all = np.zeros((H, W), dtype=np.uint32)
        valid_count_all = np.zeros((H, W), dtype=np.uint32)

        # -------------------------
        # 分块处理
        # -------------------------
        for r0 in range(0, H, ROW_BLOCK):
            r1 = min(r0 + ROW_BLOCK, H)
            print(f"Year {year} -> rows {r0}:{r1} ...")

            # 只读取判水所需的两个波段，顺序为 [swir1, g]，shape = (Ty, 2, block_h, W)
            # 用正交索引(oindex)：zarr v3 基本索引不支持 ndarray/list，oindex 在 v2/v3 均可用
            arr = original.oindex[year_tidx, [IDX_SWIR1, IDX_G], r0:r1, :]

            swir1 = arr[:, 0, :, :]
            g = arr[:, 1, :, :]

            valid = (
                (swir1 != NODATA) &
                (g != NODATA)
            )

            denom = g + swir1
            safe = valid & (np.abs(denom) > 1e-6)

            mndwi = np.full_like(g, np.nan, dtype=np.float32)
            mndwi[safe] = (g[safe] - swir1[safe]) / denom[safe]

            # 只使用 MNDWI 判水
            water = safe & (mndwi > MNDWI_THRESHOLD)

            water_count_block = water.sum(axis=0, dtype=np.uint32)
            valid_count_block = safe.sum(axis=0, dtype=np.uint32)

            water_count_all[r0:r1, :] = water_count_block
            valid_count_all[r0:r1, :] = valid_count_block

        # -------------------------
        # 计算频率（所有像素，valid_count=0 的保持 NaN）
        # -------------------------
        with np.errstate(invalid='ignore', divide='ignore'):
            freq = np.where(
                valid_count_all > 0,
                water_count_all.astype(np.float32) / valid_count_all.astype(np.float32),
                np.nan
            )

        # -------------------------
        # 分类
        # -------------------------
        lt = classify_landtype(
            freq=freq,
            land_max=LAND_MAX_FREQ,
            water_min=WATER_MIN_FREQ,
        )

        # -------------------------
        # 写回 Zarr
        # -------------------------
        landtype_arr[:, :] = lt
        freq_arr[:, :] = np.where(np.isfinite(freq), freq, -1.0).astype(np.float32)
        valid_arr[:, :] = np.minimum(
            valid_count_all, np.iinfo(np.uint16).max
        ).astype(np.uint16)

        # attrs
        root[landtype_name].attrs.update({
            "year": int(year),
            "class_values": [0, 1, 2],
            "class_meanings": ["intertidal", "land", "permanent_water"],
            "method": "yearly_inundation_frequency",
            "water_rule": f"(MNDWI > {MNDWI_THRESHOLD})",
            "frequency_rule": f"land<= {LAND_MAX_FREQ}, water>= {WATER_MIN_FREQ}, else intertidal",
            "no_obs_default": "land (1)",
            "source_var": "original",
            "nodata": float(NODATA),
        })

        root[freq_name].attrs.update({
            "year": int(year),
            "long_name": f"inundation frequency in {year}",
            "valid_range": [0.0, 1.0],
            "missing_value": -1.0,
        })

        root[valid_name].attrs.update({
            "year": int(year),
            "long_name": f"number of valid observations used in {year}",
        })

        # 统计输出
        freq_valid = freq[np.isfinite(freq)]
        if freq_valid.size > 0:
            print(f"\nYear {year} frequency summary:")
            print("freq min   :", float(np.min(freq_valid)))
            print("freq p1    :", float(np.percentile(freq_valid, 1)))
            print("freq p5    :", float(np.percentile(freq_valid, 5)))
            print("freq p25   :", float(np.percentile(freq_valid, 25)))
            print("freq p50   :", float(np.percentile(freq_valid, 50)))
            print("freq p75   :", float(np.percentile(freq_valid, 75)))
            print("freq p95   :", float(np.percentile(freq_valid, 95)))
            print("freq p99   :", float(np.percentile(freq_valid, 99)))
            print("freq max   :", float(np.max(freq_valid)))

        n_land = int((lt == 1).sum())
        n_intertidal = int((lt == 0).sum())
        n_water = int((lt == 2).sum())

        print(f"\nYear {year} done.")
        print(f"Land pixels         : {n_land}")
        print(f"Intertidal pixels   : {n_intertidal}")
        print(f"Permanent water     : {n_water}")
        print("Written arrays:")
        print(f"  - {landtype_name}")
        print(f"  - {freq_name}")
        print(f"  - {valid_name}")

    print("\nAll years done. Existing 'landtype' was not modified.")


if __name__ == "__main__":
    main()