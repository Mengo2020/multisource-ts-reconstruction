# -*- coding: utf-8 -*-
"""
验证 Zarr 数据是否成功写入

检查内容：
1. 整体结构：所有数组 + attrs
2. original：抽查值、非 nodata 像元比例
3. time_ns：日期范围、数量、是否重复
4. tide_height + tide_pixel_map：潮高数据
5. sensor_1d：传感器来源标记
6. landtype_YYYY / inundation_frequency_YYYY / valid_obs_count_YYYY
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ZARR_PATH  # noqa: E402

NODATA = -9999.0


def sep(title):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print('=' * 60)


def main():
    root = zarr.open_group(ZARR_PATH, mode="r")

    # ------------------------------------------------------------------
    # 1. 整体结构
    # ------------------------------------------------------------------
    sep("1. Zarr 整体结构")
    print(f"路径: {ZARR_PATH}")
    print("\n[attrs]")
    for k, v in root.attrs.items():
        print(f"  {k}: {v}")

    print("\n[arrays]")
    for name in sorted(root.array_keys()):
        arr = root[name]
        print(f"  {name:32s} shape={str(arr.shape):24s} dtype={str(arr.dtype):8s}  chunks={arr.chunks}")

    # ------------------------------------------------------------------
    # 2. original
    # ------------------------------------------------------------------
    sep("2. original 影像数据")
    if "original" not in root:
        print("❌ 缺少 original 数组！")
    else:
        orig = root["original"]
        T, B, H, W = orig.shape
        print(f"shape = {orig.shape}  (T, B, H, W) = ({T}, {B}, {H}, {W})")
        print(f"dtype = {orig.dtype}, chunks = {orig.chunks}")

        sample_tidx = [0, T // 2, T - 1]
        for ti in sample_tidx:
            band0 = orig[ti, 0, :, :]
            non_nodata = np.count_nonzero(band0 != np.float32(NODATA))
            ratio = non_nodata / band0.size
            valid_vals = band0[band0 != np.float32(NODATA)]
            if valid_vals.size > 0:
                vmin, vmax, vmean = (
                    float(valid_vals.min()),
                    float(valid_vals.max()),
                    float(valid_vals.mean()),
                )
            else:
                vmin = vmax = vmean = float("nan")
            print(
                f"  t={ti:4d}: 非nodata占比={ratio*100:6.2f}%  "
                f"有效值 min={vmin:.4f} max={vmax:.4f} mean={vmean:.4f}"
            )
            if ratio == 0.0:
                print("     ⚠️ 该时间点全为 nodata")

    # ------------------------------------------------------------------
    # 3. time_ns
    # ------------------------------------------------------------------
    sep("3. time_ns 时间轴")
    if "time_ns" not in root:
        print("❌ 缺少 time_ns 数组！")
    else:
        time_ns = root["time_ns"][:].astype(np.int64)
        times = pd.to_datetime(time_ns, unit="ns")
        print(f"时间点数: {len(times)}")
        print(f"开始日期: {times[0].date()}")
        print(f"结束日期: {times[-1].date()}")
        dup = times.duplicated().sum()
        print(f"重复时间点数: {dup}  {'✅ 无重复' if dup == 0 else '⚠️ 存在重复！'}")
        print(f"年份分布:\n{pd.Series(times.year).value_counts().sort_index().to_string()}")

    # ------------------------------------------------------------------
    # 4. tide_height + tide_pixel_map
    # ------------------------------------------------------------------
    sep("4. tide_height 潮高")
    if "tide_height" not in root:
        print("❌ 缺少 tide_height 数组（尚未运行 04_write_tide.py）")
    else:
        tide = root["tide_height"][:].astype(np.float32)
        valid_mask = (tide != NODATA) & ~np.isnan(tide)
        n_valid = int(np.sum(valid_mask))
        n_total = tide.size
        print(f"shape = {tide.shape}")
        print(f"有效潮高: {n_valid}/{n_total} ({n_valid/n_total*100:.1f}%)")
        valid = tide[valid_mask]
        if valid.size > 0:
            print(f"潮高范围: {valid.min():.3f} ~ {valid.max():.3f} m")
            print(f"潮高均值: {valid.mean():.3f} m")

    if "tide_pixel_map" not in root:
        print("❌ 缺少 tide_pixel_map 数组")
    else:
        pmap = root["tide_pixel_map"]
        data = pmap[:]
        n_mapped = int(np.sum(data >= 0))
        n_grids = int(np.max(data)) + 1
        print(f"\ntide_pixel_map shape={pmap.shape}")
        print(f"  格网内像素: {n_mapped}/{data.size} ({n_mapped/data.size*100:.1f}%)")
        print(f"  格网数: {n_grids}")

    # ------------------------------------------------------------------
    # 5. sensor_1d
    # ------------------------------------------------------------------
    sep("5. sensor_1d 传感器来源")
    if "sensor_1d" not in root:
        print("❌ 缺少 sensor_1d 数组（尚未运行 06_write_landsat.py）")
    else:
        sensor = root["sensor_1d"][:].astype(np.uint8)
        n_s2 = int(np.sum(sensor == 0))
        n_ls = int(np.sum(sensor == 1))
        print(f"Sentinel: {n_s2}")
        print(f"Landsat:  {n_ls}")
        # 预览前 10 个
        times = pd.to_datetime(root["time_ns"][:], unit="ns")
        print("预览（前 10 个）:")
        for i in range(min(10, len(times))):
            tag = "Landsat" if sensor[i] else "Sentinel"
            print(f"  {times[i].date()}  {tag}")

    # ------------------------------------------------------------------
    # 6. landtype / 频率 / 有效观测
    # ------------------------------------------------------------------
    sep("6. landtype_YYYY / 频率 / 有效观测")
    lt_names = sorted([n for n in root.array_keys() if n.startswith("landtype_")])
    if not lt_names:
        print("❌ 未发现 landtype_YYYY 数组（尚未运行 05_write_landtype.py）")
    else:
        for lt_name in lt_names:
            year = lt_name.split("_")[-1]
            freq_name = f"inundation_frequency_{year}"
            valid_name = f"valid_obs_count_{year}"
            print(f"\n----- {year} -----")

            lt = root[lt_name][:].astype(np.uint8)
            uniq, counts = np.unique(lt, return_counts=True)
            meaning = {0: "intertidal", 1: "land", 2: "permanent_water", 255: "unclassified"}
            print(f"  landtype 类别统计:")
            for u, c in zip(uniq, counts):
                print(f"    {u:>3d} ({meaning.get(int(u), '?'):<16s}): {c}")

            # 检查 landtype attrs
            lt_arr = root[lt_name]
            if lt_arr.attrs:
                print(f"  attrs:")
                for k, v in lt_arr.attrs.items():
                    print(f"    {k}: {v}")

            if freq_name in root:
                freq_arr = root[freq_name]
                freq = freq_arr[:].astype(np.float32)
                valid_freq = freq[freq >= 0]
                print(f"  频率: 有效像元={valid_freq.size}, 缺失(-1)={freq.size - valid_freq.size}")
                if valid_freq.size > 0:
                    print(
                        f"    min={valid_freq.min():.4f} p25={np.percentile(valid_freq, 25):.4f} "
                        f"p50={np.percentile(valid_freq, 50):.4f} p75={np.percentile(valid_freq, 75):.4f} "
                        f"max={valid_freq.max():.4f}"
                    )
                if freq_arr.attrs:
                    print(f"  attrs: {dict(freq_arr.attrs)}")
            else:
                print(f"  ⚠️ 缺少 {freq_name}")

            if valid_name in root:
                v_arr = root[valid_name]
                voc = v_arr[:].astype(np.uint16)
                print(
                    f"  有效观测数: min={voc.min()} max={voc.max()} "
                    f"mean={voc.mean():.2f}  (>0像元数={int(np.count_nonzero(voc))})"
                )
                if v_arr.attrs:
                    print(f"  attrs: {dict(v_arr.attrs)}")
            else:
                print(f"  ⚠️ 缺少 {valid_name}")

    # ------------------------------------------------------------------
    sep("验证完成")
    print("如以上各项均非全空/全 nodata，且统计值合理，则数据写入成功。")


if __name__ == "__main__":
    main()