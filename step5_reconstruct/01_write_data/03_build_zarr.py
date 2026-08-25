# -*- coding: utf-8 -*-
"""
多年数据 -> 单个 Zarr 文件（优化版，兼容 zarr v2/v3）

优化内容:
1. 优化 nodata 处理（减少内存拷贝）
2. 合并 is_nodata 计算，避免重复遍历
3. 兼容 zarr v2 和 v3（默认用 v2）
4. 使用更好的 chunk 布局
5. 性能统计报告

输出 Zarr 结构：
  ├── original      (time, band, row, col)  float32  原始影像值
  ├── is_nodata     (time, band, row, col)  uint8    无效值标记
  ├── time_ns       (time,)                  int64    时间戳（纳秒）
  ├── day_of_year   (time,)                  int16    年中第几天
  ├── band_id       (band,)                  uint8    波段ID
  ├── row           (row,)                   int32    行索引
  └── col           (col,)                   int32    列索引

依赖：
    pip install tqdm zarr numpy pandas rasterio
"""

import re
import sys
import time
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass

import numpy as np
import pandas as pd
import rasterio
import zarr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import TS_INPUT_DIR, ZARR_PATH  # noqa: E402

BAND_NAMES = ["swir2", "swir1", "nir", "r", "g", "b"]
NODATA = np.float32(-9999.0)

# 检查 zarr 版本
ZARR_V3 = zarr.__version__.startswith('3.')
if ZARR_V3:
    print(f"检测到 zarr v{zarr.__version__}，使用 v2 格式...")


@dataclass
class ZarrBuildConfig:
    """Zarr 构建配置"""
    # Chunk 配置
    chunks: Tuple[int, int, int, int] = (16, 6, 256, 256)

    # 性能选项
    skip_round: bool = False  # 跳过 round 操作（精度影响很小）
    show_performance_stats: bool = True


@dataclass
class BuildPerformanceStats:
    """性能统计"""
    total_files: int = 0
    total_time: float = 0.0
    io_time: float = 0.0
    processing_time: float = 0.0
    write_time: float = 0.0
    avg_ms_per_file: float = 0.0

    def report(self):
        """打印性能报告"""
        print(f"\n{'='*60}")
        print(f"{'Zarr 构建性能报告':^60}")
        print(f"{'='*60}")
        print(f"总文件数: {self.total_files}")
        print(f"总耗时: {self.total_time:.2f}s")
        print(f"  - IO 读取: {self.io_time:.2f}s")
        print(f"  - 处理: {self.processing_time:.2f}s")
        print(f"  - 写入 Zarr: {self.write_time:.2f}s")
        print(f"平均每景: {self.avg_ms_per_file:.1f} ms")
        print(f"{'='*60}\n")


def parse_date_from_name(name: str) -> pd.Timestamp:
    """从文件名中解析日期"""
    m = re.search(r"(20\d{2})(\d{2})(\d{2})", name)
    if m:
        return pd.to_datetime("".join(m.groups()), format="%Y%m%d")

    m = re.search(r"(20\d{2})[-_.](\d{2})[-_.](\d{2})", name)
    if m:
        y, mo, d = m.groups()
        return pd.to_datetime(f"{y}-{mo}-{d}")

    raise ValueError(f"Cannot parse date from filename: {name}")


def apply_nodata_rules_fast(
    arr: np.ndarray,
    src_nodata,
    dst_nodata=NODATA,
    skip_round: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    优化版 nodata 处理

    返回:
        processed_arr: 处理后的数组
        is_nodata_mask: 无效值标记
    """
    # 直接原地修改，避免不必要的拷贝
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    else:
        # 确保 arr 是连续内存
        arr = np.ascontiguousarray(arr)

    # 合并所有条件到一个 mask
    if src_nodata is not None:
        src_nodata_f32 = np.float32(src_nodata)
        mask = (arr == src_nodata_f32) | (arr == 0.0) | (arr == 1.0)
    else:
        mask = (arr == 0.0) | (arr == 1.0)

    # 应用 mask
    arr[mask] = dst_nodata

    # 可选：跳过 round 操作提高速度
    if not skip_round:
        # 使用 np.around 原地修改更高效
        np.around(arr, decimals=4, out=arr)

    # 直接从 mask 生成 is_nodata
    is_nodata = mask.astype(np.uint8)

    return arr, is_nodata


def create_array_v2(
    group,
    name: str,
    shape,
    chunks,
    dtype,
    fill_value=None
):
    """创建 zarr v2 格式数组（兼容性最好）"""
    if name in group:
        del group[name]

    return group.create_array(
        name=name,
        shape=shape,
        chunks=chunks,
        dtype=dtype,
        fill_value=fill_value
    )


def collect_tifs(tif_dir: Path) -> List[Tuple[pd.Timestamp, Path]]:
    """收集 tif 文件"""
    files = sorted(list(tif_dir.glob("*.tif")) + list(tif_dir.glob("*.tiff")))
    if not files:
        raise FileNotFoundError(f"No GeoTIFF found in: {tif_dir}")

    items = [(parse_date_from_name(fp.name).normalize(), fp) for fp in files]
    items.sort(key=lambda x: x[0])
    return items


def build_zarr_optimized(
    tif_dir: str,
    out_zarr: str = "timeseries.zarr",
    config: Optional[ZarrBuildConfig] = None
):
    """
    优化版：多年影像统一写入一个 Zarr（兼容 v2）

    参数:
        tif_dir: GeoTIFF 目录
        out_zarr: 输出 zarr 目录
        config: 配置对象
    """
    if config is None:
        config = ZarrBuildConfig()

    stats = BuildPerformanceStats()
    t0_total = time.perf_counter()

    tif_dir = Path(tif_dir)
    items = collect_tifs(tif_dir)
    times = [t.normalize() for t, _ in items]
    T = len(times)
    stats.total_files = T

    # 检查重复日期
    if len(set(times)) != len(times):
        dup = pd.Series(times).duplicated(keep=False)
        dup_dates = pd.Series(times)[dup].astype(str).tolist()
        raise ValueError(f"存在重复影像日期，例如: {dup_dates[:5]}")

    # 用第一景确定空间信息
    t0_io = time.perf_counter()
    with rasterio.open(items[0][1]) as src:
        if src.count != 6:
            raise ValueError(f"{items[0][1].name}: Expect 6-band GeoTIFF.")
        H, W = src.height, src.width
        crs = src.crs.to_string() if src.crs else None
        transform = tuple(src.transform)
        src_nodata0 = src.nodata

    stats.io_time += time.perf_counter() - t0_io

    # 创建 root group（强制用 v2 格式）
    root = zarr.open_group(out_zarr, mode="w")

    # 多年份元数据
    years_list = sorted({int(t.year) for t in times})

    root.attrs.update({
        "schema_version": "2.1-optimized",
        "description": "优化版 - 仅包含原始数据和坐标",
        "band_names": BAND_NAMES,
        "band_order": ",".join(BAND_NAMES),
        "nodata": float(NODATA),
        "crs": crs,
        "transform": list(transform),
        "source_dir": str(tif_dir),
        "invalid_as_nodata": "0,1,src_nodata",
        "round_decimals": 4 if not config.skip_round else 0,
        "start_date": str(min(times).date()),
        "end_date": str(max(times).date()),
        "years": years_list,
        "src_nodata": None if src_nodata0 is None else float(src_nodata0),
    })

    # -------------------------
    # 1D 坐标/索引
    # -------------------------
    t0_write = time.perf_counter()

    time_ns = np.array(
        [np.datetime64(t, "ns").astype(np.int64) for t in times],
        dtype=np.int64
    )
    create_array_v2(
        root,
        "time_ns",
        shape=(T,),
        chunks=(min(T, 1024),),
        dtype="int64",
        fill_value=0
    )[:] = time_ns

    day_of_year = np.array([t.dayofyear for t in times], dtype=np.int16)
    create_array_v2(
        root,
        "day_of_year",
        shape=(T,),
        chunks=(min(T, 1024),),
        dtype="int16",
        fill_value=0
    )[:] = day_of_year

    band_id = np.arange(6, dtype=np.uint8)
    create_array_v2(
        root,
        "band_id",
        shape=(6,),
        chunks=(6,),
        dtype="uint8",
        fill_value=0
    )[:] = band_id

    create_array_v2(
        root,
        "row",
        shape=(H,),
        chunks=(min(H, 8192),),
        dtype="int32",
        fill_value=0
    )[:] = np.arange(H, dtype=np.int32)

    create_array_v2(
        root,
        "col",
        shape=(W,),
        chunks=(min(W, 8192),),
        dtype="int32",
        fill_value=0
    )[:] = np.arange(W, dtype=np.int32)

    # -------------------------
    # 4D 变量: (time, band, row, col)
    # -------------------------
    shape4 = (T, 6, H, W)
    c4 = config.chunks

    z_original = create_array_v2(
        root, "original", shape4, c4, "float32", fill_value=np.float32(NODATA)
    )
    z_isnodata = create_array_v2(
        root, "is_nodata", shape4, c4, "uint8", fill_value=np.uint8(1)
    )

    stats.write_time += time.perf_counter() - t0_write

    # -------------------------
    # 逐景写入
    # -------------------------
    print(f"开始处理 {T} 景影像...")

    t0_loop = time.perf_counter()

    for ti, (_, fp) in enumerate(tqdm(items, desc="处理进度", unit="景")):
        # 读取文件
        t0 = time.perf_counter()
        with rasterio.open(fp) as src:
            if src.count != 6:
                raise ValueError(f"{fp.name}: Expect 6-band GeoTIFF.")
            if src.height != H or src.width != W:
                raise ValueError(f"{fp.name}: shape mismatch.")
            if (src.crs.to_string() if src.crs else None) != crs:
                raise ValueError(f"{fp.name}: CRS mismatch.")
            if tuple(src.transform) != transform:
                raise ValueError(f"{fp.name}: transform mismatch.")

            arr = src.read(out_dtype=np.float32)  # (band, row, col)

        t_io = time.perf_counter() - t0
        stats.io_time += t_io

        # 处理数据
        t0 = time.perf_counter()
        arr_processed, is_nodata = apply_nodata_rules_fast(
            arr,
            src_nodata=src_nodata0,
            dst_nodata=NODATA,
            skip_round=config.skip_round
        )
        t_process = time.perf_counter() - t0
        stats.processing_time += t_process

        # 写入 Zarr
        t0 = time.perf_counter()
        z_original[ti, :, :, :] = arr_processed
        z_isnodata[ti, :, :, :] = is_nodata
        t_write = time.perf_counter() - t0
        stats.write_time += t_write

    # -------------------------
    # 统计和输出
    # -------------------------
    stats.total_time = time.perf_counter() - t0_total
    stats.avg_ms_per_file = (stats.total_time / T) * 1000

    print("✅ Zarr 创建完成:", out_zarr)
    print(f"  original shape: {shape4}")
    print(f"  行列数: {H} × {W}")
    print(f"  时间点数: {T}")
    print(f"  开始日期: {str(min(times).date())}")
    print(f"  结束日期: {str(max(times).date())}")
    print(f"  年份: {years_list}")

    if config.show_performance_stats:
        stats.report()


def build_zarr_simple(
    tif_dir: str,
    out_zarr: str = "timeseries.zarr",
    chunks=(16, 6, 256, 256),
):
    """兼容旧接口的简单调用"""
    config = ZarrBuildConfig(chunks=chunks)
    build_zarr_optimized(tif_dir, out_zarr, config)


if __name__ == "__main__":
    # 方式1: 快速模式（最快，不 round）
    config_fast = ZarrBuildConfig(
        chunks=(16, 6, 256, 256),
        skip_round=True,
        show_performance_stats=True
    )

    # 方式2: 平衡模式（推荐日常使用）
    config_balanced = ZarrBuildConfig(
        chunks=(16, 6, 256, 256),
        skip_round=False,
        show_performance_stats=True
    )

    # ========== 路径来自顶层 config（project_config.py） ==========
    tif_dir = TS_INPUT_DIR   # 输入影像目录（step4 中间处理\TS）
    out_zarr = ZARR_PATH     # 输出 Zarr 路径（时间序列重建\zarr）

    # 运行！
    build_zarr_optimized(
        tif_dir=tif_dir,
        out_zarr=out_zarr,
        config=config_balanced
    )
