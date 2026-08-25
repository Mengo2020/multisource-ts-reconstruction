# -*- coding: utf-8 -*-
"""
从年度重建 Zarr 中读取指定数组，输出每个时间点的多波段 GeoTIFF。
压缩方式：LZW，nodata = -9999.0
波段顺序：0=swir2,1=swir1,2=nir,3=r,4=g,5=b

可选导出变量：
    combined  混合值（有效观测保留原值、缺失用重建填充）—— 推荐，最适合目视查看
    deal      纯重建值（全部由模型拟合得到）
    original  原始观测值
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import RESULTS_DIR, TIF_OUTPUT_DIR  # noqa: E402


def parse_date_from_time_ns(time_ns: int) -> str:
    """
    将纳秒时间戳转换为 YYYYMMDD 字符串。
    """
    ts = pd.Timestamp(time_ns, unit='ns')
    return ts.strftime("%Y%m%d")


def export_array_to_tif(
    zarr_path: str,
    out_dir: str,
    var_name: str = "combined",
    compress_lzw: bool = True,
    max_outputs: int = None,
):
    """
    从 Zarr 中读取指定 4D 数组，逐时间点输出为多波段 GeoTIFF。

    Parameters
    ----------
    zarr_path : str
        Zarr 数据集路径（年度重建结果，如 ZZZ_2019_result.zarr）
    out_dir : str
        输出 TIFF 文件的目录（将自动创建）
    var_name : str
        要导出的数组名：'combined' / 'deal' / 'original'
    compress_lzw : bool
        是否使用 LZW 压缩
    max_outputs : int, optional
        最多导出前 N 个时间点（None 表示全部）
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 打开 Zarr 根组
    root = zarr.open_group(zarr_path, mode='r')

    # 2. 读取空间信息（从根属性）
    if 'transform' not in root.attrs:
        raise KeyError("Zarr 根属性缺少 'transform'，无法确定仿射变换")
    if 'crs' not in root.attrs:
        raise KeyError("Zarr 根属性缺少 'crs'，无法确定投影")
    transform = Affine(*root.attrs['transform'])
    crs = root.attrs['crs']
    nodata = root.attrs.get('nodata', -9999.0)

    # 3. 读取目标数组并获取维度
    # 数组形状: (time, band, row, col)
    if var_name not in root:
        raise KeyError(f"Zarr 中不存在数组 '{var_name}'，可用: {list(root.array_keys())}")
    arr = root[var_name]
    T, B, H, W = arr.shape
    if B != 6:
        raise ValueError(f"{var_name} 数组波段数为 {B}，期望 6 波段")

    # 4. 读取波段名称（确认顺序）
    band_names = root.attrs.get('band_names', None)
    if band_names is None:
        band_names = [f"band_{i}" for i in range(B)]
    # 预期顺序: ["swir2","swir1","nir","r","g","b"]
    print(f"导出变量: {var_name}")
    print(f"波段顺序: {band_names}")
    print(f"时间点数: {T}")

    # 5. 获取时间坐标（用于命名输出文件）
    time_ns_arr = root['time_ns'][:]   # (T,)
    if len(time_ns_arr) != T:
        raise RuntimeError("time_ns 长度与目标数组时间维不一致")

    # 6. 准备 TIFF 写入参数
    tiff_options = {
        'driver': 'GTiff',
        'width': W,
        'height': H,
        'count': B,
        'dtype': 'float32',
        'crs': crs,
        'transform': transform,
        'nodata': nodata,
        'compress': 'lzw' if compress_lzw else None,
        'tiled': True,
        'blockxsize': 256,
        'blockysize': 256,
    }

    n_out = T if max_outputs is None else min(max_outputs, T)

    # 7. 遍历每个时间点，写入 TIFF
    for ti in range(n_out):
        # 读取该时刻的 6 波段数据: shape (B, H, W)
        data = arr[ti, :, :, :]   # 索引顺序 (band, row, col)
        # 确保是连续 float32
        data = np.ascontiguousarray(data, dtype=np.float32)

        # 生成输出文件名：使用日期字符串（不加前缀）
        date_str = parse_date_from_time_ns(int(time_ns_arr[ti]))
        out_tif = out_dir / f"{date_str}.tif"

        with rasterio.open(out_tif, 'w', **tiff_options) as dst:
            dst.write(data)   # 写入所有波段（顺序与数组一致）

            # 为每个波段添加描述（波段名称）
            for i, name in enumerate(band_names, start=1):
                dst.set_band_description(i, name)

        print(f"[{ti+1}/{n_out}] 已输出: {out_tif}")

    print(f"完成！共输出 {n_out} 个 TIFF 文件到 {out_dir}")


if __name__ == "__main__":
    # 年度重建结果 zarr 路径（由 step5 config 的 RESULTS_DIR 定位）
    YEAR = 2019
    ZARR_PATH = os.path.join(RESULTS_DIR, f"ZZZ_{YEAR}_result.zarr")
    # 输出目录（按变量名自动建子目录）
    OUTPUT_DIR = os.path.join(TIF_OUTPUT_DIR, str(YEAR))
    # 导出哪个变量：combined（推荐）/ deal / original
    VAR_NAME = "deal"
    # None=全部；想先试看几张可设个上限，如 max_outputs=10
    MAX_OUTPUTS = None

    export_array_to_tif(
        zarr_path=ZARR_PATH,
        out_dir=OUTPUT_DIR,
        var_name=VAR_NAME,
        compress_lzw=True,
        max_outputs=MAX_OUTPUTS,
    )