# -*- coding: utf-8 -*-
"""
薄云预处理（纯数据清洗，不涉及任何模型拟合）

依据：Sun et al. (2024) "Synthesizing Landsat images using time series model-fitting
methods for China's coastal areas against sparse and irregular observations",
GIScience & Remote Sensing, 61:1, 2421574.

方法（论文式 6，假薄雾/薄云移除）：
    对每个像元、每一年，取 BLUE 波段（band 5 = b）该年全部有效观测，计算 μ、σ。
    若某观测满足
        outlier = (BLUE > μ + 1.5σ)  OR  (BLUE > 0.15)
    则将该观测标记为薄云，并在清洗输出中把该时刻所有波段置为 NODATA（整景剔除）。
    水体（landtype == 2）不处理薄云，避免把高反射水体误判为云。

输出 Zarr 结构：
  ├── original        (time, band, row, col)  float32  清洗后影像（薄云观测置 NODATA）
  ├── is_nodata       (time, band, row, col)  uint8    无效值标记（含薄云）
  ├── thincloud_mask  (time, row, col)        uint8    薄云标记（1=薄云）
  ├── time_ns / day_of_year / tide_height / band_id / row / col / sensor_1d
  ├── landtype_YYYY   (row, col)              uint8    年度地物分类
  └── crs / transform 等 attrs

依赖：
    pip install tqdm zarr numpy pandas
"""

from pathlib import Path
from typing import Optional, Dict
from dataclasses import dataclass
import logging
import sys
import time

import numpy as np
import pandas as pd
import zarr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ZARR_PATH, ZARR_CLEANED_PATH  # noqa: E402

BAND_NAMES = ["swir2", "swir1", "nir", "r", "g", "b"]
NODATA = np.float32(-9999.0)

# BLUE 波段索引（b 在第 5 位）
BLUE_BAND = 5

# 薄云检测参数（论文式 6 标定值）
THIN_CLOUD_DYNAMIC_N = 1.5       # 动态阈值倍数 n
THIN_CLOUD_FIXED_THRESH = 0.15   # 固定阈值 t
MIN_VALID_FOR_THINCLOUD = 3      # 有效观测少于此数不处理

# 不处理薄云的地物类型（永久水体）
WATER_LANDTYPE = 2


@dataclass
class CleanConfig:
    """薄云清洗配置"""
    chunks: tuple = (16, 6, 256, 256)
    block_rows: int = 256
    block_cols: int = 256
    log_level: str = "INFO"
    show_progress: bool = True


@dataclass
class CleanStats:
    """清洗统计"""
    total_pixels: int = 0
    total_time: float = 0.0
    thincloud_obs_count: int = 0
    water_pixels: int = 0

    def report(self):
        rate = self.thincloud_obs_count / self.total_pixels if self.total_pixels > 0 else 0
        print(f"\n{'='*60}")
        print(f"{'薄云清洗报告':^60}")
        print(f"{'='*60}")
        print(f"影像大小: {self.total_pixels:,} 像素")
        print(f"跳过水体: {self.water_pixels:,} 像素 ({self.water_pixels/self.total_pixels*100:.1f}%)")
        print(f"薄云标记: {self.thincloud_obs_count:,} 观测次 (平均每像素 {rate:.1f} 次)")
        print(f"耗时: {self.total_time:.1f}s")
        print(f"{'='*60}\n")


def setup_logger(config: CleanConfig) -> logging.Logger:
    logger = logging.getLogger("ThinCloudClean")
    logger.setLevel(getattr(logging, config.log_level))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        logger.addHandler(handler)
    return logger


def create_array(group, name, shape, chunks, dtype, fill_value=None):
    if name in group:
        del group[name]
    return group.create_array(
        name=name, shape=shape, chunks=chunks,
        dtype=dtype, fill_value=fill_value,
    )


def run_thincloud_clean(
    input_zarr_path: str,
    output_zarr_path: str,
    config: Optional[CleanConfig] = None,
):
    """
    读取 Zarr，逐像元逐年检测薄云，输出清洗后的 Zarr。
    """
    config = config or CleanConfig()
    logger = setup_logger(config)

    logger.info("=" * 60)
    logger.info("薄云预处理（纯清洗，不拟合）")
    logger.info("=" * 60)
    logger.info(f"Input : {input_zarr_path}")
    logger.info(f"Output: {output_zarr_path}")

    stats = CleanStats()
    t0_total = time.perf_counter()

    # ========== 读取输入 ==========
    t0_io = time.perf_counter()
    in_root = zarr.open_group(input_zarr_path, mode="r")

    for v in ["original", "time_ns"]:
        if v not in in_root:
            raise KeyError(f"输入 Zarr 缺少必要数组: {v}")

    original_in = in_root["original"]
    T, B, H, W = original_in.shape
    if B != 6:
        raise ValueError(f"original 波段数为 {B}，期望 6 波段")
    stats.total_pixels = H * W

    time_ns = in_root["time_ns"][:]
    times = pd.to_datetime(time_ns, unit="ns")
    year_arr = pd.DatetimeIndex(times).year.to_numpy()
    years = sorted(np.unique(year_arr).tolist())
    logger.info(f"数据尺寸: T={T}, B={B}, H={H}, W={W}")
    logger.info(f"检测年份: {years}")

    # 收集各年份 landtype
    landtype_by_year: Dict[int, np.ndarray] = {}
    for y in years:
        lname = f"landtype_{y}"
        if lname in in_root:
            landtype_by_year[y] = in_root[lname][:]
        else:
            logger.warning(f"缺少 {lname}，该年将不区分水体")
            landtype_by_year[y] = None

    pass  # IO time not tracked separately

    # ========== 创建输出 ==========
    root = zarr.open_group(output_zarr_path, mode="w")

    root.attrs.update(dict(in_root.attrs))
    root.attrs.update({
        "schema_version": "thincloud-clean-1.0",
        "description": "薄云预处理清洗结果",
        "method": "Sun et al. 2024 Eq.6: outlier=(BLUE>mu+1.5sigma) OR (BLUE>0.15)",
        "thincloud_dynamic_n": THIN_CLOUD_DYNAMIC_N,
        "thincloud_fixed_thresh": THIN_CLOUD_FIXED_THRESH,
        "source_zarr": input_zarr_path,
        "water_landtype_excluded": WATER_LANDTYPE,
    })

    c4 = config.chunks
    c3 = (c4[0], c4[2], c4[3])

    # 1D 坐标原样复制
    for name, dtype, fill in [
        ("time_ns", "int64", 0),
        ("day_of_year", "int16", 0),
        ("band_id", "uint8", 0),
        ("row", "int32", 0),
        ("col", "int32", 0),
        ("sensor_1d", "uint8", 0),
    ]:
        if name in in_root:
            z_arr = in_root[name]
            data = z_arr[:]
            create_array(root, name, data.shape, z_arr.chunks, dtype, fill)[:] = data

    # tide_height
    if "tide_height" in in_root:
        z_arr = in_root["tide_height"]
        data = z_arr[:]
        create_array(root, "tide_height", data.shape, z_arr.chunks, "float32", NODATA)[:] = data

    # tide_pixel_map
    if "tide_pixel_map" in in_root:
        z_arr = in_root["tide_pixel_map"]
        data = z_arr[:]
        create_array(root, "tide_pixel_map", data.shape, z_arr.chunks, "int32", -1)[:] = data

    # landtype_YYYY
    for y, lt in landtype_by_year.items():
        if lt is not None:
            create_array(root, f"landtype_{y}", (H, W), (c4[2], c4[3]), "uint8", 0)[:] = lt

    # 清洗输出数组
    original_out = create_array(root, "original", (T, B, H, W), c4, "float32", NODATA)
    is_nodata_out = create_array(root, "is_nodata", (T, B, H, W), c4, "uint8", 1)
    thincloud_out = create_array(root, "thincloud_mask", (T, H, W), c3, "uint8", 0)

    # ========== 分块向量化处理 ==========
    original_in_arr = in_root["original"]

    # 预计算每年的时间索引
    year_tidx = {y: np.where(year_arr == y)[0] for y in years}

    # 按行分块（列方向全宽，减少循环）
    for r0 in tqdm(range(0, H, config.block_rows), desc="清洗", unit="row",
                   disable=not config.show_progress):
        r1 = min(r0 + config.block_rows, H)
        rb = r1 - r0

        # 读取该块全时段 6 波段 (T, 6, rb, W)
        block = original_in_arr[:, :, r0:r1, :].astype(np.float32)
        # 该块各年 landtype
        block_lt = {y: (lt[r0:r1, :] if lt is not None else None)
                    for y, lt in landtype_by_year.items()}

        # 清洗块
        cleaned_block = block.copy()
        thincloud_block = np.zeros((T, rb, W), dtype=np.uint8)

        for y in years:
            tidx = year_tidx[y]
            if tidx.size == 0:
                continue

            lt = block_lt[y]
            # 提取该年该块 BLUE 波段 (Ty, rb, W)
            blue_year = block[tidx, BLUE_BAND, :, :]  # (Ty, rb, W)

            # 有效值 mask
            valid = (blue_year != NODATA)  # (Ty, rb, W)
            valid_count = valid.sum(axis=0)  # (rb, W) 每个像素有效观测数

            # 跳过有效观测过少的像素
            mask_skip = valid_count < MIN_VALID_FOR_THINCLOUD

            # 计算 μ 和 σ（沿时间轴）
            blue_valid = np.where(valid, blue_year, np.nan)
            with np.errstate(all='ignore'):
                mu = np.nanmean(blue_valid, axis=0)     # (rb, W)
                sigma = np.nanstd(blue_valid, axis=0)   # (rb, W)

            # 动态阈值
            dynamic_thresh = mu + THIN_CLOUD_DYNAMIC_N * sigma  # (rb, W)
            fixed_thresh = THIN_CLOUD_FIXED_THRESH

            # 逐时间检测薄云 (Ty, rb, W)
            # 式 6: outlier = (BLUE > μ + 1.5σ) OR (BLUE > 0.15)
            tc_mask = (blue_year > dynamic_thresh[np.newaxis, :, :]) | \
                      (blue_year > fixed_thresh)

            # 跳过有效观测不足的像素
            tc_mask[:, mask_skip] = False

            # 水体不处理
            if lt is not None:
                water_mask = (lt == WATER_LANDTYPE)  # (rb, W)
                tc_mask[:, water_mask] = False
                stats.water_pixels += int(water_mask.sum())

            # 整景剔除：被标记的时刻将该像素所有波段置 NODATA
            for t_local in range(tc_mask.shape[0]):
                pixel_mask = tc_mask[t_local]  # (rb, W)
                if pixel_mask.any():
                    cleaned_block[tidx[t_local], :, pixel_mask] = NODATA

            # 记录薄云 mask
            thincloud_block[tidx] = tc_mask.astype(np.uint8)

            stats.thincloud_obs_count += int(tc_mask.sum())

        # 更新 is_nodata
        is_nodata_block = (cleaned_block == NODATA).astype(np.uint8)

        # 写回
        original_out[:, :, r0:r1, :] = cleaned_block
        is_nodata_out[:, :, r0:r1, :] = is_nodata_block
        thincloud_out[:, r0:r1, :] = thincloud_block

    stats.total_time = time.perf_counter() - t0_total

    if stats.total_pixels:
        logger.info(stats.report())
    logger.info("=" * 60)
    logger.info("薄云清洗完成！")
    logger.info(f"输出: {output_zarr_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    config = CleanConfig(
        block_rows=256,
        block_cols=256,
        log_level="INFO",
        show_progress=True,
    )

    input_zarr = ZARR_PATH
    output_zarr = ZARR_CLEANED_PATH

    run_thincloud_clean(
        input_zarr_path=input_zarr,
        output_zarr_path=output_zarr,
        config=config,
    )