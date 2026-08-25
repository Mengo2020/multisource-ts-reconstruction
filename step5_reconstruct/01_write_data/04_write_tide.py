# -*- coding: utf-8 -*-
"""
04_write_tide.py

将潮高数据写入 Zarr（追加到已有 Zarr 中）

输入：
  - tide_grid.csv          （01_create_grid.py）
  - tide_height_grid.csv   （02获取潮高/get_tide_height.m）
  - 已有 Zarr              （03_build_zarr.py）

输出（追加到 Zarr）：
  ├── tide_height     (time, n_grids)     float32  潮高值，NaN → -9999
  └── tide_pixel_map  (H, W)              int32    每个像素所属格网索引（-1=格网外）

依赖：
    pip install zarr numpy pandas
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


def build_pixel_map(
    H: int, W: int,
    transform: tuple,
    grid_df: pd.DataFrame,
) -> np.ndarray:
    """
    根据格网划分，为每个像素分配所属格网索引

    参数:
        H, W: 影像行列数
        transform: (a, b, c, d, e, f) 仿射变换，像素中心坐标:
                   x = c + (col-1)*a + 0.5*a
                   y = f + (row-1)*e + 0.5*e
        grid_df: 格网定义表，含 left, right, bottom, top

    返回:
        pixel_map: (H, W) int32, -1 = 格网外
    """
    a, b, c, d, e, f = transform

    # 像素中心坐标
    col_centers = c + np.arange(W, dtype=np.float64) * a + 0.5 * a  # (W,)
    row_centers = f + np.arange(H, dtype=np.float64) * e + 0.5 * e  # (H,)
    xx, yy = np.meshgrid(col_centers, row_centers)  # (H, W)

    pixel_map = np.full((H, W), -1, dtype=np.int32)

    for idx, row in grid_df.iterrows():
        left = row["left"]
        right = row["right"]
        bottom = row["bottom"]
        top = row["top"]

        mask = (xx >= left) & (xx < right) & (yy >= bottom) & (yy < top)
        pixel_map[mask] = idx

    n_mapped = (pixel_map >= 0).sum()
    total = H * W
    print(f"  像素→格网映射: {n_mapped}/{total} ({n_mapped/total*100:.1f}%) 在格网内")

    return pixel_map


def write_tide_height_to_zarr(
    zarr_path: str,
    tide_csv: str,
    grid_csv: str,
    tide_height_name: str = "tide_height",
):
    """
    写入潮高数据到 Zarr
    """
    # ========== 1. 读取潮高数据 ==========
    print("=" * 60)
    print("读取潮高数据...")
    df = pd.read_csv(tide_csv)
    print(f"  总记录: {len(df)}")

    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.normalize()
    grid_ids = df["grid_id"].unique()
    n_grids = len(grid_ids)
    dates = sorted(df["date"].unique())
    n_dates = len(dates)
    print(f"  格网数: {n_grids}, 天数: {n_dates}")

    # 构建 (n_dates, n_grids) 矩阵
    date_to_idx = {d: i for i, d in enumerate(dates)}
    grid_to_idx = {g: i for i, g in enumerate(grid_ids)}

    tide_matrix = np.full((n_dates, n_grids), np.nan, dtype=np.float32)

    for _, row in df.iterrows():
        ti = date_to_idx[row["date"]]
        gi = grid_to_idx[row["grid_id"]]
        tide_matrix[ti, gi] = row["tide_height"]

    valid = ~np.isnan(tide_matrix)
    print(f"  有效潮高: {valid.sum()}/{tide_matrix.size} ({valid.sum()/tide_matrix.size*100:.1f}%)")
    if valid.any():
        print(f"  潮高范围: {np.nanmin(tide_matrix):.3f} ~ {np.nanmax(tide_matrix):.3f} m")

    # ========== 2. 读取格网定义 ==========
    print(f"\n读取格网定义...")
    grid_df = pd.read_csv(grid_csv)
    print(f"  格网: {len(grid_df)}")

    # ========== 3. 按日期对齐到 Zarr ==========
    print(f"\n打开 Zarr: {zarr_path}")
    root = zarr.open_group(zarr_path, mode="a")

    time_ns = root["time_ns"][:]
    zarr_times = pd.to_datetime(time_ns, unit="ns").normalize()
    T = len(zarr_times)

    print(f"  Zarr 时间点数: {T}")

    # 对齐（潮高数据是全时间序列，Zarr 可能只有部分日期）
    tide_aligned = np.full((T, n_grids), NODATA, dtype=np.float32)

    n_matched = 0
    for ti, zt in enumerate(zarr_times):
        if zt in date_to_idx:
            csv_ti = date_to_idx[zt]
            tide_aligned[ti, :] = np.where(
                np.isnan(tide_matrix[csv_ti, :]),
                NODATA,
                tide_matrix[csv_ti, :]
            )
            n_matched += 1

    print(f"  日期匹配: {n_matched}/{T}")

    # ========== 4. 计算像素→格网映射 ==========
    print(f"\n计算像素→格网映射...")
    H = root["row"].shape[0]
    W = root["col"].shape[0]
    transform = tuple(root.attrs.get("transform"))[:6]

    pixel_map = build_pixel_map(H, W, transform, grid_df)

    # ========== 5. 写入 Zarr ==========
    print(f"\n写入 Zarr...")

    # 5a. 潮高值 (T, n_grids)
    if tide_height_name in root:
        print(f"  删除已有: {tide_height_name}")
        del root[tide_height_name]

    z_tide = root.create_array(
        name=tide_height_name,
        shape=(T, n_grids),
        chunks=(min(T, 1024), n_grids),
        dtype="float32",
        fill_value=NODATA,
    )
    z_tide[:] = tide_aligned
    print(f"  ✓ {tide_height_name}: {z_tide.shape}")

    # 5b. 像素→格网映射 (H, W)
    map_name = "tide_pixel_map"
    if map_name in root:
        print(f"  删除已有: {map_name}")
        del root[map_name]

    z_map = root.create_array(
        name=map_name,
        shape=(H, W),
        chunks=(min(H, 8192), min(W, 8192)),
        dtype="int32",
        fill_value=-1,
    )
    z_map[:] = pixel_map
    print(f"  ✓ {map_name}: {z_map.shape}")

    # 属性（仅保留必要信息）
    root.attrs["has_tide_height"] = True

    # ========== 6. 验证 ==========
    print(f"\n{'=' * 60}")
    print("验证...")
    read_back = root[tide_height_name][:]
    n_valid = (read_back != NODATA).sum()
    print(f"  {tide_height_name} 形状: {read_back.shape}")
    print(f"  有效数据: {n_valid}/{read_back.size} ({n_valid/read_back.size*100:.1f}%)")

    print(f"\n✅ 潮高数据写入完成!")
    print(f"  文件: {zarr_path}")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    zarr_path = ZARR_PATH
    tide_csv = os.path.join(script_dir, "tide_height_grid.csv")
    grid_csv = os.path.join(script_dir, "tide_grid.csv")

    write_tide_height_to_zarr(
        zarr_path=zarr_path,
        tide_csv=tide_csv,
        grid_csv=grid_csv,
        tide_height_name="tide_height",
    )