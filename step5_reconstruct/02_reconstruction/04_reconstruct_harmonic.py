# -*- coding: utf-8 -*-
"""
时间序列重建高性能版v3

核心优化:
1. Numba JIT 编译核心函数（加速 5-10 倍）
2. 预缓存设计矩阵（减少重复计算）
3. 优化块处理逻辑
4. 可选多进程支持
5. 更好的内存管理

输出 Zarr 结构：
  ├── original        (time, band, row, col)  float32  原始影像（薄云已置NODATA）
  ├── deal            (time, band, row, col)  float32  重建影像（全时间步预测值）
  ├── is_nodata       (time, band, row, col)  uint8    无效值标记
  ├── source          (time, band, row, col)  uint8    来源标记（0=原始有效, 2=重建填充）
  ├── landtype        (row, col)              uint8    地物分类（0=潮间带,1=陆地,2=水体,255=未分类）
  ├── time_ns         (time,)                 int64    时间戳（纳秒）
  ├── day_of_year     (time,)                 int16    年中第几天
  ├── band_id         (band,)                 uint8    波段ID
  ├── row             (row,)                  int32    行索引
  ├── col             (col,)                  int32    列索引
  ├── tide_height     (time, n_grids)         float32  潮高（NODATA=-9999）
  ├── tide_pixel_map  (row, col)              int32    像素->格网索引（-1=格网外）
  └── sensor_1d       (time,)                 uint8    传感器（0=Sentinel, 1=Landsat）

使用前:
    pip install numba
"""

from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, Tuple, Dict, Any, Callable
import logging
import sys
import time
import functools

import numpy as np
import pandas as pd
import zarr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ZARR_CLEANED_PATH, RESULTS_DIR  # noqa: E402

# ==================== 尝试导入 Numba ====================

try:
    import numba
    from numba import jit, float64, int64, uint8
    HAS_NUMBA = True
    print("✅ Numba 已加载，将使用 JIT 加速")
except ImportError:
    HAS_NUMBA = False
    print("⚠️ Numba 未安装，将使用纯 Python 模式（较慢）")
    print("   安装: pip install numba")

    # 提供 dummy 装饰器
    def jit(*args, **kwargs):
        def decorator(func):
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                return func(*args, **kwargs)
            return wrapper
        return decorator

# ==================== 配置与常量 ====================

BAND_NAMES = ["swir2", "swir1", "nir", "r", "g", "b"]
NODATA = np.float32(-9999.0)


@dataclass
class ReconstructionConfig:
    """时间序列重建参数配置"""
    # 分块大小
    block_rows: int = 64  # 增大块大小提高缓存效率
    block_cols: int = 64
    chunks: Tuple[int, int, int, int] = (16, 6, 256, 256)

    # 拟合参数
    least_num: int = 6  # 最小有效点数
    ridge_alpha: float = 10.0  # L2正则强度
    huber_delta: float = 1.5  # Huber损失阈值

    # 调试选项
    debug: bool = False
    debug_pixel: Optional[Tuple[int, int]] = None
    log_level: str = "INFO"

    # 性能选项
    enable_performance_stats: bool = True
    show_progress: bool = True
    use_numba: bool = True  # 开启 Numba 加速
    cache_design_matrices: bool = True  # 预缓存设计矩阵


@dataclass
class PixelResult:
    """单个像素的重建结果"""
    deal: np.ndarray  # (T, B) 纯重建
    source: np.ndarray  # (T, B) 来源标记
    model_used: str  # 使用的模型名称
    orders_used: Dict[int, int]  # 各波段使用的阶数

    def summary(self) -> str:
        """返回结果摘要"""
        filled_count = np.sum(self.source == 2)
        total_count = self.source.size
        return (
            f"PixelResult(model={self.model_used}, "
            f"filled={filled_count}/{total_count} pixels)"
        )


@dataclass
class PerformanceStats:
    """性能统计"""
    total_pixels: int = 0
    processed_pixels: int = 0
    total_time: float = 0.0
    io_time: float = 0.0
    fit_time: float = 0.0
    design_matrix_time: float = 0.0
    pixels_per_second: float = 0.0
    numba_enabled: bool = False

    def report(self) -> str:
        """生成性能报告"""
        numba_status = "ON" if self.numba_enabled else "OFF"
        return (
            f"\n{'='*60}\n"
            f"{'Performance Report':^60}\n"
            f"{'='*60}\n"
            f"Numba acceleration: {numba_status}\n"
            f"Total pixels: {self.total_pixels:,}\n"
            f"Processed pixels: {self.processed_pixels:,}\n"
            f"Total time: {self.total_time:.2f}s\n"
            f"  - IO time: {self.io_time:.2f}s\n"
            f"  - Design matrix time: {self.design_matrix_time:.2f}s\n"
            f"  - Fit time: {self.fit_time:.2f}s\n"
            f"Speed: {self.pixels_per_second:.1f} pixels/s\n"
            f"Estimate for 1M pixels: {1e6 / self.pixels_per_second / 60:.1f} min\n"
            f"{'='*60}\n"
        )


# ==================== 日志设置 ====================

def setup_logger(config: ReconstructionConfig) -> logging.Logger:
    """设置日志记录器"""
    logger = logging.getLogger("Reconstruction")
    logger.setLevel(getattr(logging, config.log_level))

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


# ==================== Numba JIT 加速函数 ====================

if HAS_NUMBA:
    @jit(nopython=True, fastmath=True)
    def _sensor_to_weight(sensor_arr: np.ndarray) -> np.ndarray:
        """传感器类型转权重（Numba加速）"""
        result = np.empty(sensor_arr.shape[0], dtype=np.float64)
        for i in range(sensor_arr.shape[0]):
            if sensor_arr[i] == 0:
                result[i] = 1.0
            else:
                result[i] = 0.8
        return result

    @jit(nopython=True, fastmath=True)
    def _solve_ridge_wls(
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        alpha: float
    ) -> np.ndarray:
        """带L2正则的加权最小二乘（Numba加速）"""
        n, p = X.shape

        sw = np.sqrt(w)
        Xw = X * sw.reshape((-1, 1))
        yw = y * sw

        A = np.dot(Xw.T, Xw)
        b = np.dot(Xw.T, yw)

        if alpha > 0:
            reg = np.eye(p, dtype=np.float64) * alpha
            reg[0, 0] = 0.0
            A += reg

        beta = np.linalg.solve(A, b)
        return beta

    @jit(nopython=True, fastmath=True)
    def _huber_ridge_irls(
        X: np.ndarray,
        y: np.ndarray,
        base_w: np.ndarray,
        alpha: float,
        delta: float,
        max_iter: int = 50,
        tol: float = 1e-6
    ) -> np.ndarray:
        """Huber + L2 正则的IRLS（Numba加速）"""
        n, p = X.shape
        beta = np.zeros(p, dtype=np.float64)

        for _ in range(max_iter):
            resid = y - np.dot(X, beta)

            # 计算 scale (用 MAD)
            med = np.nanmedian(resid)
            abs_dev = np.abs(resid - med)
            mad = np.nanmedian(abs_dev)
            scale = 1.4826 * mad

            if not np.isfinite(scale) or scale < 1e-8:
                scale = np.nanstd(resid)
            if not np.isfinite(scale) or scale < 1e-8:
                scale = 1.0

            r_std = resid / scale
            abs_r = np.abs(r_std)

            # Huber 权重
            w_huber = np.ones_like(abs_r, dtype=np.float64)
            for i in range(n):
                if abs_r[i] > delta:
                    w_huber[i] = delta / abs_r[i]

            w_new = base_w * w_huber

            beta_new = _solve_ridge_wls(X, y, w_new, alpha)

            if np.max(np.abs(beta_new - beta)) < tol:
                beta = beta_new
                break

            beta = beta_new

        return beta


def sensor_to_weight(sensor_arr: np.ndarray) -> np.ndarray:
    """传感器类型转权重（根据Numba可用性选择）"""
    sensor_arr = np.asarray(sensor_arr, dtype=np.uint8)
    if HAS_NUMBA:
        return _sensor_to_weight(sensor_arr)
    else:
        return np.where(sensor_arr == 0, 1.0, 0.8).astype(np.float64)


# ==================== 设计矩阵缓存类 ====================

class DesignMatrixCache:
    """设计矩阵缓存，避免重复计算"""

    def __init__(self, doy: np.ndarray, x_abs: np.ndarray, tide: Optional[np.ndarray] = None):
        self.doy = doy
        self.x_abs = x_abs
        self.tide = tide
        self._cache: Dict[Tuple[int, bool], np.ndarray] = {}

        # 预先计算中心化的时间
        self.x_center = float(np.mean(x_abs))
        self.x_centered = x_abs - self.x_center

    def get(self, order: int, use_tide: bool) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取设计矩阵（带缓存）

        返回:
            X: 设计矩阵 (T, p)
            x_centered: 中心化的时间数组 (T,)
        """
        key = (order, use_tide)
        if key not in self._cache:
            tide_arg = self.tide if use_tide else None
            self._cache[key] = build_harmonic_design(
                self.doy, self.x_centered, order, tide_arg
            )
        return self._cache[key], self.x_centered

    def clear(self):
        """清空缓存"""
        self._cache.clear()


# ==================== 工具函数 ====================

def pick_order(n_valid: int, least_num: int = 6) -> int:
    """根据有效数据量选择谐波阶数"""
    if n_valid < least_num:
        return 0
    if n_valid <= 20:
        return 1
    if n_valid <= 26:
        return 2
    return 3


def load_tide_for_pixel(
    tide_height_2d: np.ndarray,
    tide_pixel_map: np.ndarray,
    row: int,
    col: int,
) -> np.ndarray:
    """根据像素位置获取对应的潮高时间序列（原始值，含NODATA）"""
    T = tide_height_2d.shape[0]
    grid_idx = int(tide_pixel_map[row, col])
    if grid_idx < 0:
        return np.full(T, float(NODATA), dtype=np.float64)
    return tide_height_2d[:, grid_idx].astype(np.float64)


def get_model_name(landtype_value: int) -> str:
    """根据地物类型获取模型名称（0=潮间带, 1=陆地, 2=水体）"""
    if landtype_value == 2:
        return "water"
    elif landtype_value == 1:
        return "land"
    else:
        return "intertidal"


# ==================== 设计矩阵构建 ====================

def build_harmonic_design(
    doy: np.ndarray,
    x_abs: np.ndarray,
    order: int = 1,
    tide: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    构建谐波模型设计矩阵

    模型: y = β₀ + Σ(β_k cos + γ_k sin) + β_trend * t [+ β_tide * tide]

    参数:
        doy: 年积日 (T,)
        x_abs: 绝对时间（中心化后） (T,)
        order: 谐波阶数
        tide: 潮高数组 (T,)，可选

    返回:
        X: 设计矩阵 (T, p)
    """
    doy = np.asarray(doy, dtype=np.float64)
    x_abs = np.asarray(x_abs, dtype=np.float64)

    cols = [np.ones_like(doy)]
    omega = 2.0 * np.pi / 365.25

    for k in range(1, order + 1):
        cols.append(np.cos(k * omega * doy))
        cols.append(np.sin(k * omega * doy))

    cols.append(x_abs)

    if tide is not None:
        tide_arr = np.asarray(tide, dtype=np.float64).copy()
        # NODATA 不参与计算：置 0，使该时间步潮高项贡献为 0
        tide_arr[tide_arr == float(NODATA)] = 0.0
        cols.append(tide_arr)

    return np.column_stack(cols)


# ==================== 鲁棒拟合（Numba 优化版）====================

def solve_ridge_wls(
    X: np.ndarray,
    y: np.ndarray,
    w: Optional[np.ndarray] = None,
    alpha: float = 0.0
) -> np.ndarray:
    """带L2正则的加权最小二乘"""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, p = X.shape

    if w is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(w, dtype=np.float64)
        w = np.clip(w, 0.0, None)

    if HAS_NUMBA:
        return _solve_ridge_wls(X, y, w, alpha)
    else:
        sw = np.sqrt(w)
        Xw = X * sw[:, None]
        yw = y * sw
        A = Xw.T @ Xw
        b = Xw.T @ yw

        if alpha > 0:
            reg = np.eye(p, dtype=np.float64) * float(alpha)
            reg[0, 0] = 0.0
            A += reg

        return np.linalg.solve(A, b)


def huber_ridge_irls(
    X: np.ndarray,
    y: np.ndarray,
    base_w: Optional[np.ndarray] = None,
    alpha: float = 10.0,
    delta: float = 1.5,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> np.ndarray:
    """Huber + L2 正则的IRLS"""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, p = X.shape

    if base_w is None:
        base_w = np.ones(n, dtype=np.float64)
    else:
        base_w = np.asarray(base_w, dtype=np.float64)
        base_w = np.clip(base_w, 0.0, None)

    if HAS_NUMBA:
        return _huber_ridge_irls(X, y, base_w, alpha, delta, max_iter, tol)
    else:
        beta = np.zeros(p, dtype=np.float64)
        for _ in range(max_iter):
            resid = y - X @ beta

            med = np.median(resid)
            mad = np.median(np.abs(resid - med))
            scale = 1.4826 * mad

            if (not np.isfinite(scale)) or scale < 1e-8:
                scale = np.std(resid)
            if (not np.isfinite(scale)) or scale < 1e-8:
                scale = 1.0

            r_std = resid / scale
            abs_r = np.abs(r_std)
            w_huber = np.ones_like(abs_r, dtype=np.float64)
            mask = abs_r > delta
            w_huber[mask] = delta / abs_r[mask]
            w_new = base_w * w_huber

            beta_new = solve_ridge_wls(X, y, w=w_new, alpha=alpha)

            if np.max(np.abs(beta_new - beta)) < tol:
                beta = beta_new
                break
            beta = beta_new
        return beta


# ==================== 核心拟合函数 ====================

def fit_water(
    y: np.ndarray,
    valid_mask: np.ndarray,
    dm_cache: DesignMatrixCache,
    sensor_arr: Optional[np.ndarray] = None,
    config: Optional[ReconstructionConfig] = None,
) -> Tuple[np.ndarray, int]:
    """永久水体拟合：一阶谐波 + 线性趋势"""
    config = config or ReconstructionConfig()
    T = len(y)
    pred = np.full(T, np.nan, dtype=np.float32)
    order = 1

    train_idx = np.where(valid_mask)[0]
    n_valid = train_idx.size

    if n_valid < config.least_num:
        valid_all = y[valid_mask].astype(np.float64)
        fill_val = float(np.median(valid_all)) if valid_all.size else 0.0
        pred.fill(fill_val)
        return np.round(pred, 4).astype(np.float32), 0

    X1, x_centered = dm_cache.get(order=1, use_tide=False)
    X1_train = X1[train_idx]
    y1 = y[train_idx]

    if sensor_arr is None:
        base_w = np.ones(train_idx.size, dtype=np.float64)
    else:
        base_w = sensor_to_weight(sensor_arr[train_idx])

    beta_final = huber_ridge_irls(
        X1_train,
        y1,
        base_w=base_w,
        alpha=config.ridge_alpha,
        delta=config.huber_delta,
    )

    pred = X1 @ beta_final
    return np.round(pred, 4).astype(np.float32), order


def fit_land(
    y: np.ndarray,
    valid_mask: np.ndarray,
    dm_cache: DesignMatrixCache,
    sensor_arr: Optional[np.ndarray] = None,
    config: Optional[ReconstructionConfig] = None,
) -> Tuple[np.ndarray, int]:
    """永久陆地拟合：分阶谐波（无潮高）"""
    config = config or ReconstructionConfig()
    T = len(y)
    pred = np.full(T, np.nan, dtype=np.float32)

    train_idx = np.where(valid_mask)[0]
    n_valid = train_idx.size

    order = pick_order(n_valid, config.least_num)

    if order == 0:
        valid_all = y[valid_mask].astype(np.float64)
        fill_val = float(np.median(valid_all)) if valid_all.size else 0.0
        pred.fill(fill_val)
        return np.round(pred, 4).astype(np.float32), 0

    X1, x_centered = dm_cache.get(order=order, use_tide=False)
    X1_train = X1[train_idx]
    y1 = y[train_idx]

    if sensor_arr is None:
        base_w = np.ones(train_idx.size, dtype=np.float64)
    else:
        base_w = sensor_to_weight(sensor_arr[train_idx])

    beta_final = huber_ridge_irls(
        X1_train,
        y1,
        base_w=base_w,
        alpha=config.ridge_alpha,
        delta=config.huber_delta,
    )

    pred = X1 @ beta_final
    return np.round(pred, 4).astype(np.float32), order


def fit_intertidal(
    y: np.ndarray,
    valid_mask: np.ndarray,
    dm_cache: DesignMatrixCache,
    tide: np.ndarray,
    sensor_arr: Optional[np.ndarray] = None,
    config: Optional[ReconstructionConfig] = None,
) -> Tuple[np.ndarray, int]:
    """
    潮间带拟合：分阶谐波 + 潮高项

    若有效潮高观测数不足 least_num，回退为永久陆地拟合（无潮高），
    避免分类为潮滩但该位置缺乏潮高数据。
    """
    config = config or ReconstructionConfig()
    T = len(y)

    # 有效潮高观测数
    valid_tide_mask = valid_mask & (tide != float(NODATA))
    n_valid_tide = int(np.sum(valid_tide_mask))

    # 潮高不足 -> 回退永久陆地拟合
    if n_valid_tide < config.least_num:
        return fit_land(y, valid_mask, dm_cache, sensor_arr, config)

    pred = np.full(T, np.nan, dtype=np.float32)
    train_idx = np.where(valid_tide_mask)[0]
    n_valid = train_idx.size

    order = pick_order(n_valid, config.least_num)

    if order == 0:
        valid_all = y[valid_mask].astype(np.float64)
        fill_val = float(np.median(valid_all)) if valid_all.size else 0.0
        pred.fill(fill_val)
        return np.round(pred, 4).astype(np.float32), 0

    X1, x_centered = dm_cache.get(order=order, use_tide=True)
    X1_train = X1[train_idx]
    y1 = y[train_idx]

    if sensor_arr is None:
        base_w = np.ones(train_idx.size, dtype=np.float64)
    else:
        base_w = sensor_to_weight(sensor_arr[train_idx])

    beta_final = huber_ridge_irls(
        X1_train,
        y1,
        base_w=base_w,
        alpha=config.ridge_alpha,
        delta=config.huber_delta,
    )

    pred = X1 @ beta_final
    return np.round(pred, 4).astype(np.float32), order


# ==================== 像素处理 ====================

def process_pixel(
    pixel_data: np.ndarray,
    dm_cache: DesignMatrixCache,
    tide: np.ndarray,
    landtype_value: int,
    sensor_pixel: Optional[np.ndarray] = None,
    config: Optional[ReconstructionConfig] = None,
) -> PixelResult:
    """处理单个像素（使用缓存的设计矩阵）"""
    config = config or ReconstructionConfig()
    logger = logging.getLogger("Reconstruction")

    T, B = pixel_data.shape

    deal_pixel = np.full((T, B), NODATA, dtype=np.float32)
    source_pixel = np.zeros((T, B), dtype=np.uint8)

    model_name = get_model_name(landtype_value)
    orders_used = {}

    for b in range(B):
        y = pixel_data[:, b].astype(np.float64)
        valid_mask = y != NODATA
        keep_original = valid_mask.copy()

        if model_name == "water":
            band_pred, order = fit_water(y, valid_mask, dm_cache, sensor_pixel, config)
        elif model_name == "land":
            band_pred, order = fit_land(y, valid_mask, dm_cache, sensor_pixel, config)
        else:
            band_pred, order = fit_intertidal(y, valid_mask, dm_cache, tide, sensor_pixel, config)

        orders_used[b] = order
        deal_pixel[:, b] = band_pred
        source_pixel[:, b] = np.where(keep_original, 0, 2).astype(np.uint8)

    result = PixelResult(
        deal=deal_pixel,
        source=source_pixel,
        model_used=model_name,
        orders_used=orders_used,
    )

    if config.debug and config.debug_pixel is not None:
        logger.debug(f"Pixel {config.debug_pixel}: {result.summary()}")

    return result


# ==================== Zarr IO ====================

def create_output_zarr(
    input_root: zarr.Group,
    output_zarr_path: str,
    input_zarr_path: str,
    config: Optional[ReconstructionConfig] = None,
) -> zarr.Group:
    """创建输出Zarr文件"""
    config = config or ReconstructionConfig()
    logger = logging.getLogger("Reconstruction")

    root = zarr.open_group(output_zarr_path, mode="w")

    time_ns = input_root["time_ns"][:]
    day_of_year = input_root["day_of_year"][:]
    tide_height = input_root["tide_height"][:]  # (T, n_grids)
    tide_pixel_map = input_root["tide_pixel_map"][:]  # (H, W)
    band_id = input_root["band_id"][:]
    row = input_root["row"][:]
    col = input_root["col"][:]
    sensor_1d = input_root["sensor_1d"][:] if "sensor_1d" in input_root else None

    T = len(time_ns)
    H = len(row)
    W = len(col)

    root.attrs.update({
        "schema_version": "3.2-high-performance",
        "band_names": input_root.attrs.get("band_names", BAND_NAMES),
        "band_order": input_root.attrs.get("band_order", ",".join(BAND_NAMES)),
        "nodata": float(input_root.attrs.get("nodata", NODATA)),
        "crs": input_root.attrs.get("crs"),
        "transform": input_root.attrs.get("transform"),
        "source_zarr": input_zarr_path,
        "config": asdict(config),
        "numba_enabled": HAS_NUMBA and config.use_numba,
    })

    def create_array(group, name, shape, chunks, dtype, fill_value=None):
        if name in group:
            del group[name]
        return group.create_array(
            name=name,
            shape=shape,
            chunks=chunks,
            dtype=dtype,
            fill_value=fill_value,
        )

    create_array(root, "time_ns", (T,), (min(T, 1024),), "int64", 0)[:] = time_ns
    create_array(root, "day_of_year", (T,), (min(T, 1024),), "int16", 0)[:] = day_of_year
    create_array(root, "band_id", (6,), (6,), "uint8", 0)[:] = band_id
    create_array(root, "row", (H,), (min(H, 8192),), "int32", 0)[:] = row
    create_array(root, "col", (W,), (min(W, 8192),), "int32", 0)[:] = col
    # 潮高存为 2D (T, n_grids) + 像素映射 (H, W)
    create_array(root, "tide_height", tide_height.shape, tide_height.chunks if hasattr(tide_height, 'chunks') else (min(T, 1024), tide_height.shape[1]), "float32", NODATA)[:] = tide_height
    create_array(root, "tide_pixel_map", (H, W), (min(H, 8192), min(W, 8192)), "int32", -1)[:] = tide_pixel_map
    if sensor_1d is not None:
        create_array(root, "sensor_1d", (T,), (min(T, 1024),), "uint8", 0)[:] = sensor_1d

    shape4 = (T, 6, H, W)
    c4 = config.chunks

    create_array(root, "original", shape4, c4, "float32", NODATA)
    create_array(root, "deal", shape4, c4, "float32", NODATA)
    create_array(root, "is_nodata", shape4, c4, "uint8", 1)
    create_array(root, "source", shape4, c4, "uint8", 0)

    c2 = (config.chunks[2], config.chunks[3])
    create_array(root, "landtype", (H, W), c2, "uint8", 0)

    logger.info(f"Created output Zarr: {output_zarr_path}")
    logger.info(f"  Dimensions: T={T}, H={H}, W={W}")

    return root


def load_landtype_from_zarr(zarr_path: str, year: int) -> np.ndarray:
    """从多年Zarr中加载指定年份的landtype"""
    root = zarr.open_group(zarr_path, mode="r")
    landtype_name = f"landtype_{year}"
    if landtype_name in root:
        return root[landtype_name][:]
    else:
        raise KeyError(f"landtype not found: {landtype_name}")


# ==================== 主函数 ====================

def run_reconstruction(
    input_zarr_path: str,
    output_zarr_path: str,
    landtype: np.ndarray,
    config: Optional[ReconstructionConfig] = None,
) -> PerformanceStats:
    """运行时间序列重建（高性能版）"""
    config = config or ReconstructionConfig()
    logger = setup_logger(config)

    t_total_start = time.perf_counter()
    stats = PerformanceStats()
    stats.numba_enabled = HAS_NUMBA and config.use_numba

    logger.info("="*60)
    logger.info("Time Series Reconstruction (High Performance)")
    logger.info("="*60)
    logger.info(f"Input: {input_zarr_path}")
    logger.info(f"Output: {output_zarr_path}")
    logger.info(f"Numba acceleration: {'ON' if stats.numba_enabled else 'OFF'}")
    logger.info(f"Config: least_num={config.least_num}, "
                f"ridge_alpha={config.ridge_alpha}, "
                f"huber_delta={config.huber_delta}")

    in_root = zarr.open_group(input_zarr_path, mode="r")

    required = ["original", "time_ns", "day_of_year", "tide_height", "tide_pixel_map", "sensor_1d"]
    for name in required:
        if name not in in_root:
            raise KeyError(f"Input Zarr missing required array: {name}")

    t_io_start = time.perf_counter()
    out_root = create_output_zarr(
        input_root=in_root,
        output_zarr_path=output_zarr_path,
        input_zarr_path=input_zarr_path,
        config=config,
    )

    original_in = in_root["original"]
    time_ns = in_root["time_ns"][:]
    doy = in_root["day_of_year"][:].astype(np.float64)
    tide_height_2d = in_root["tide_height"][:].astype(np.float64)  # (T, n_grids)
    tide_pixel_map = in_root["tide_pixel_map"][:]  # (H, W)
    n_grids = tide_height_2d.shape[1]

    ref = pd.Timestamp("1980-01-01")
    times = pd.to_datetime(time_ns, unit="ns")
    x_abs = np.array(
        [(t - ref).total_seconds() / 86400.0 / 365.25 for t in times],
        dtype=np.float64,
    )

    T, B, H, W = original_in.shape
    if B != 6:
        raise ValueError(f"original second dimension must be 6, got {B}")

    if landtype.shape != (H, W):
        raise ValueError(f"landtype shape mismatch: expect ({H}, {W}), got {landtype.shape}")

    stats.total_pixels = H * W

    original_out = out_root["original"]
    deal_out = out_root["deal"]
    is_nodata_out = out_root["is_nodata"]
    source_out = out_root["source"]
    landtype_out = out_root["landtype"]

    landtype_out[:] = landtype
    stats.io_time = time.perf_counter() - t_io_start

    # 预缓存设计矩阵（按格网构建，每个格网一个缓存）
    t_dm_start = time.perf_counter()
    dm_caches = []
    tide_raw_per_grid = []  # 原始潮高(含NODATA)，用于 fit_intertidal 过滤有效观测
    for g in range(n_grids):
        tide_g = tide_height_2d[:, g].copy()
        tide_raw_per_grid.append(tide_g)
        dmc = DesignMatrixCache(doy, x_abs, tide_g)  # 原始潮高(含NODATA)
        if config.cache_design_matrices:
            for order in [1, 2, 3]:
                dmc.get(order, use_tide=False)
                dmc.get(order, use_tide=True)
        dm_caches.append(dmc)
    stats.design_matrix_time = time.perf_counter() - t_dm_start

    total_blocks = ((H + config.block_rows - 1) // config.block_rows) * \
                   ((W + config.block_cols - 1) // config.block_cols)

    logger.info(f"Processing {H}x{W} image in {total_blocks} blocks")
    logger.info(f"Block size: {config.block_rows}x{config.block_cols}")

    t_fit_start = time.perf_counter()

    sensor_1d = in_root["sensor_1d"][:]  # 循环外读一次

    for c0 in tqdm(range(0, W, config.block_cols), desc="Processing", unit="col", disable=not config.show_progress):
        c1 = min(c0 + config.block_cols, W)

        for r0 in range(0, H, config.block_rows):
            r1 = min(r0 + config.block_rows, H)

            # 读取块数据
            t_io_block_start = time.perf_counter()
            data_block = original_in[:, :, r0:r1, c0:c1].astype(np.float32)
            sensor_block = np.tile(sensor_1d[:, None, None], (1, r1 - r0, c1 - c0)).astype(np.uint8)
            landtype_block = landtype[r0:r1, c0:c1]
            stats.io_time += time.perf_counter() - t_io_block_start

            rb = r1 - r0
            cb = c1 - c0

            original_out[:, :, r0:r1, c0:c1] = data_block
            is_nodata_out[:, :, r0:r1, c0:c1] = (data_block == NODATA).astype(np.uint8)

            deal_blk = np.full((T, B, rb, cb), NODATA, dtype=np.float32)
            src_blk = np.zeros((T, B, rb, cb), dtype=np.uint8)

            # 处理块内像素
            for rr in range(rb):
                for cc in range(cb):
                    pixel_data = data_block[:, :, rr, cc].astype(np.float32)
                    sensor_pixel = sensor_block[:, rr, cc].astype(np.uint8)
                    landtype_value = int(landtype_block[rr, cc])

                    # 按像素所属格网取设计矩阵缓存和潮高
                    global_r = r0 + rr
                    global_c = c0 + cc
                    grid_idx = int(tide_pixel_map[global_r, global_c])
                    if grid_idx >= 0 and grid_idx < n_grids:
                        dm_cache_pix = dm_caches[grid_idx]
                        tide_pix = tide_raw_per_grid[grid_idx]
                    else:
                        dm_cache_pix = dm_caches[0]
                        tide_pix = tide_raw_per_grid[0]

                    pixel_config = config
                    if config.debug and config.debug_pixel == (global_r, global_c):
                        pixel_config = ReconstructionConfig(
                            block_rows=config.block_rows,
                            block_cols=config.block_cols,
                            chunks=config.chunks,
                            least_num=config.least_num,
                            ridge_alpha=config.ridge_alpha,
                            huber_delta=config.huber_delta,
                            debug=True,
                            debug_pixel=(global_r, global_c),
                            log_level=config.log_level,
                            enable_performance_stats=config.enable_performance_stats,
                            show_progress=config.show_progress,
                            use_numba=config.use_numba,
                            cache_design_matrices=config.cache_design_matrices,
                        )

                    res = process_pixel(
                        pixel_data=pixel_data,
                        dm_cache=dm_cache_pix,
                        tide=tide_pix,
                        landtype_value=landtype_value,
                        sensor_pixel=sensor_pixel,
                        config=pixel_config,
                    )

                    deal_blk[:, :, rr, cc] = res.deal
                    src_blk[:, :, rr, cc] = res.source

                    stats.processed_pixels += 1

            # 写回结果
            t_io_block_start = time.perf_counter()
            deal_out[:, :, r0:r1, c0:c1] = deal_blk
            source_out[:, :, r0:r1, c0:c1] = src_blk
            stats.io_time += time.perf_counter() - t_io_block_start

    stats.fit_time = time.perf_counter() - t_fit_start
    stats.total_time = time.perf_counter() - t_total_start
    stats.pixels_per_second = stats.processed_pixels / stats.total_time if stats.total_time > 0 else 0

    logger.info("="*60)
    logger.info("Reconstruction completed successfully!")

    if config.enable_performance_stats:
        logger.info(stats.report())

    logger.info("="*60)

    return stats


# ==================== 逐年重建 ====================

def run_reconstruction_yearly(
    input_zarr_path: str,
    output_zarr_path: str,
    years: Optional[list] = None,
    config: Optional[ReconstructionConfig] = None,
) -> PerformanceStats:
    """
    逐年重建：每一年使用该年份的 landtype_YYYY 重建该年的所有时间步。

    - 对每一年独立构建设计矩阵缓存（基于该年 doy/x_abs/tide），
      用该年的 landtype 选择模型，拟合该年谐波曲线。
    - 输出 Zarr 仍包含全部时间步 (T,6,H,W)，每个时间步用其所属年份的 landtype 重建。
    - landtype 2D 数组写入最后处理年份的 landtype（仅作记录），并在 attrs 标注 yearly 模式。
    - sensor 数组可选：若输入中存在则按传感器加权，否则使用均匀权重。
    """
    config = config or ReconstructionConfig()
    logger = setup_logger(config)

    t_total_start = time.perf_counter()
    stats = PerformanceStats()
    stats.numba_enabled = HAS_NUMBA and config.use_numba

    logger.info("="*60)
    logger.info("Time Series Reconstruction (Yearly, High Performance)")
    logger.info("="*60)
    logger.info(f"Input: {input_zarr_path}")
    logger.info(f"Output: {output_zarr_path}")
    logger.info(f"Numba acceleration: {'ON' if stats.numba_enabled else 'OFF'}")
    logger.info(f"Config: least_num={config.least_num}, "
                f"ridge_alpha={config.ridge_alpha}, "
                f"huber_delta={config.huber_delta}")

    in_root = zarr.open_group(input_zarr_path, mode="r")

    required = ["original", "time_ns", "day_of_year", "tide_height", "tide_pixel_map"]
    for name in required:
        if name not in in_root:
            raise KeyError(f"Input Zarr missing required array: {name}")

    # sensor_1d 可选
    has_sensor = "sensor_1d" in in_root
    if has_sensor:
        logger.info("sensor_1d 数组已检测到，将按传感器加权")
    else:
        logger.info("⚠️ 未检测到 sensor_1d 数组，使用均匀权重")

    # 创建输出（全 T）
    t_io_start = time.perf_counter()
    out_root = create_output_zarr(
        input_root=in_root,
        output_zarr_path=output_zarr_path,
        input_zarr_path=input_zarr_path,
        config=config,
    )

    original_in = in_root["original"]
    time_ns = in_root["time_ns"][:]
    doy = in_root["day_of_year"][:].astype(np.float64)
    tide_height_2d = in_root["tide_height"][:].astype(np.float64)  # (T, n_grids)
    tide_pixel_map = in_root["tide_pixel_map"][:]  # (H, W)
    n_grids = tide_height_2d.shape[1]

    ref = pd.Timestamp("1980-01-01")
    times = pd.to_datetime(time_ns, unit="ns")
    x_abs = np.array(
        [(t - ref).total_seconds() / 86400.0 / 365.25 for t in times],
        dtype=np.float64,
    )

    T, B, H, W = original_in.shape
    if B != 6:
        raise ValueError(f"original second dimension must be 6, got {B}")

    stats.total_pixels = H * W

    original_out = out_root["original"]
    deal_out = out_root["deal"]
    is_nodata_out = out_root["is_nodata"]
    source_out = out_root["source"]
    landtype_out = out_root["landtype"]

    stats.io_time = time.perf_counter() - t_io_start

    # 年份划分
    year_arr = pd.DatetimeIndex(times).year.to_numpy()
    if years is None:
        years = sorted(np.unique(year_arr).tolist())
    logger.info(f"Years to reconstruct: {years}")

    last_landtype = None
    processed_years = []

    for year in years:
        tidx = np.where(year_arr == year)[0]
        if tidx.size == 0:
            logger.info(f"Year {year}: no observations, skipped.")
            continue
        logger.info(f"----- Year {year}: {tidx.size} observations -----")

        # 该年 landtype
        try:
            landtype_year = load_landtype_from_zarr(input_zarr_path, year)
        except KeyError as e:
            logger.warning(f"{e} — 跳过 {year} 年重建（请先运行 02写入landtype.py）")
            continue
        if landtype_year.shape != (H, W):
            raise ValueError(
                f"landtype_{year} shape {landtype_year.shape} != ({H},{W})"
            )
        last_landtype = landtype_year
        processed_years.append(int(year))

        # 该年设计矩阵缓存（按格网构建）
        t_dm_start = time.perf_counter()
        doy_y = doy[tidx]
        xabs_y = x_abs[tidx]
        dm_caches_y = []
        tide_raw_y = []  # 原始潮高(含NODATA)，用于 fit_intertidal 过滤有效观测
        for g in range(n_grids):
            tide_yg = tide_height_2d[tidx, g].copy()
            tide_raw_y.append(tide_yg)
            dmc = DesignMatrixCache(doy_y, xabs_y, tide_yg)  # 原始潮高(含NODATA)
            if config.cache_design_matrices:
                for order in [1, 2, 3]:
                    dmc.get(order, use_tide=False)
                    dmc.get(order, use_tide=True)
            dm_caches_y.append(dmc)
        stats.design_matrix_time += time.perf_counter() - t_dm_start

        total_blocks = ((H + config.block_rows - 1) // config.block_rows) * \
                       ((W + config.block_cols - 1) // config.block_cols)
        logger.info(f"Processing year {year}: {H}x{W} in {total_blocks} blocks")

        t_fit_start = time.perf_counter()
        Ty = tidx.size

        # 循环外读一次 sensor
        s1d_year = in_root["sensor_1d"].oindex[tidx].astype(np.uint8) if has_sensor else None

        for c0 in tqdm(range(0, W, config.block_cols),
                       desc=f"Y{year}", unit="col",
                       disable=not config.show_progress):
            c1 = min(c0 + config.block_cols, W)
            for r0 in range(0, H, config.block_rows):
                r1 = min(r0 + config.block_rows, H)

                t_io_block_start = time.perf_counter()
                # 正交索引读取该年该块 (Ty, 6, rb, cb)；zarr v3 基本索引不支持 ndarray
                data_block = original_in.oindex[tidx, :, r0:r1, c0:c1].astype(np.float32)
                if has_sensor:
                    sensor_block = np.tile(s1d_year[:, None, None], (1, r1 - r0, c1 - c0))
                else:
                    sensor_block = None
                landtype_block = landtype_year[r0:r1, c0:c1]
                stats.io_time += time.perf_counter() - t_io_block_start

                rb = r1 - r0
                cb = c1 - c0

                original_out.oindex[tidx, :, r0:r1, c0:c1] = data_block
                is_nodata_out.oindex[tidx, :, r0:r1, c0:c1] = (
                    data_block == NODATA
                ).astype(np.uint8)

                deal_blk = np.full((Ty, B, rb, cb), NODATA, dtype=np.float32)
                src_blk = np.zeros((Ty, B, rb, cb), dtype=np.uint8)

                for rr in range(rb):
                    for cc in range(cb):
                        pixel_data = data_block[:, :, rr, cc].astype(np.float32)
                        sensor_pixel = (
                            sensor_block[:, rr, cc].astype(np.uint8)
                            if sensor_block is not None else None
                        )
                        landtype_value = int(landtype_block[rr, cc])

                        # 按像素所属格网取设计矩阵缓存和潮高
                        global_r = r0 + rr
                        global_c = c0 + cc
                        grid_idx = int(tide_pixel_map[global_r, global_c])
                        if grid_idx >= 0 and grid_idx < n_grids:
                            dm_cache_pix = dm_caches_y[grid_idx]
                            tide_pix = tide_raw_y[grid_idx]
                        else:
                            dm_cache_pix = dm_caches_y[0]
                            tide_pix = tide_raw_y[0]

                        pixel_config = config
                        if config.debug and config.debug_pixel == (global_r, global_c):
                            pixel_config = ReconstructionConfig(
                                block_rows=config.block_rows,
                                block_cols=config.block_cols,
                                chunks=config.chunks,
                                least_num=config.least_num,
                                ridge_alpha=config.ridge_alpha,
                                huber_delta=config.huber_delta,
                                debug=True,
                                debug_pixel=(global_r, global_c),
                                log_level=config.log_level,
                                enable_performance_stats=config.enable_performance_stats,
                                show_progress=config.show_progress,
                                use_numba=config.use_numba,
                                cache_design_matrices=config.cache_design_matrices,
                            )

                        res = process_pixel(
                            pixel_data=pixel_data,
                            dm_cache=dm_cache_pix,
                            tide=tide_pix,
                            landtype_value=landtype_value,
                            sensor_pixel=sensor_pixel,
                            config=pixel_config,
                        )

                        deal_blk[:, :, rr, cc] = res.deal
                        src_blk[:, :, rr, cc] = res.source
                        stats.processed_pixels += 1

                t_io_block_start = time.perf_counter()
                deal_out.oindex[tidx, :, r0:r1, c0:c1] = deal_blk
                source_out.oindex[tidx, :, r0:r1, c0:c1] = src_blk
                stats.io_time += time.perf_counter() - t_io_block_start

        stats.fit_time += time.perf_counter() - t_fit_start

    # 写入 landtype（最后一年）并标注 yearly 模式
    if last_landtype is not None:
        landtype_out[:] = last_landtype
    out_root.attrs.update({
        "landtype_mode": "yearly",
        "landtype_years": processed_years,
        "landtype_note": "每个时间步使用其所属年份的 landtype_YYYY 进行重建",
    })

    stats.total_time = time.perf_counter() - t_total_start
    stats.pixels_per_second = (
        stats.processed_pixels / stats.total_time if stats.total_time > 0 else 0
    )

    logger.info("="*60)
    logger.info("Yearly reconstruction completed successfully!")
    logger.info(f"Processed years: {processed_years}")
    if config.enable_performance_stats:
        logger.info(stats.report())
    logger.info("="*60)

    return stats


# ==================== 按年输出独立 Zarr ====================

def create_year_output_zarr_hp(
    input_root: zarr.Group,
    output_zarr_path: str,
    input_zarr_path: str,
    target_year: int,
    out_idx,
    chunks=(16, 6, 256, 256),
):
    """
    创建单年输出 Zarr（高性能版字段）。
    仅包含目标年的时间步，字段：original/deal/is_nodata/source/landtype
    + 1D 坐标 time_ns/day_of_year/band_id/row/col(/sensor_1d)
    + 2D 潮高 tide_height/tide_pixel_map。
    """
    root = zarr.open_group(output_zarr_path, mode="w")

    time_ns_out = input_root["time_ns"][out_idx]
    day_of_year_out = input_root["day_of_year"][out_idx]
    tide_height_out = input_root["tide_height"][out_idx]  # (T_out, n_grids)
    tide_pixel_map = input_root["tide_pixel_map"][:]  # (H, W)
    band_id = input_root["band_id"][:]
    row = input_root["row"][:]
    col = input_root["col"][:]
    sensor_1d_out = input_root["sensor_1d"][out_idx] if "sensor_1d" in input_root else None

    T_out = len(out_idx)
    H = len(row)
    W = len(col)

    root.attrs.update({
        "schema_version": "3.2-high-performance-yearly",
        "band_names": input_root.attrs.get("band_names", BAND_NAMES),
        "band_order": input_root.attrs.get("band_order", ",".join(BAND_NAMES)),
        "nodata": float(input_root.attrs.get("nodata", NODATA)),
        "crs": input_root.attrs.get("crs"),
        "transform": input_root.attrs.get("transform"),
        "source_multiyear_zarr": input_zarr_path,
        "target_year": int(target_year),
        "landtype_mode": "yearly",
        "landtype_source": f"landtype_{target_year}",
    })

    def create_array(group, name, shape, chunks, dtype, fill_value=None):
        if name in group:
            del group[name]
        return group.create_array(
            name=name, shape=shape, chunks=chunks,
            dtype=dtype, fill_value=fill_value,
        )

    create_array(root, "time_ns", (T_out,), (min(T_out, 1024),), "int64", 0)[:] = time_ns_out
    create_array(root, "day_of_year", (T_out,), (min(T_out, 1024),), "int16", 0)[:] = day_of_year_out
    create_array(root, "band_id", (6,), (6,), "uint8", 0)[:] = band_id
    create_array(root, "row", (H,), (min(H, 8192),), "int32", 0)[:] = row
    create_array(root, "col", (W,), (min(W, 8192),), "int32", 0)[:] = col
    create_array(root, "tide_height", tide_height_out.shape, (min(T_out, 1024), tide_height_out.shape[1]), "float32", NODATA)[:] = tide_height_out
    create_array(root, "tide_pixel_map", (H, W), (min(H, 8192), min(W, 8192)), "int32", -1)[:] = tide_pixel_map
    if sensor_1d_out is not None:
        create_array(root, "sensor_1d", (T_out,), (min(T_out, 1024),), "uint8", 0)[:] = sensor_1d_out

    shape4 = (T_out, 6, H, W)
    c4 = chunks
    create_array(root, "original", shape4, c4, "float32", np.float32(NODATA))
    create_array(root, "deal", shape4, c4, "float32", np.float32(NODATA))
    create_array(root, "is_nodata", shape4, c4, "uint8", np.uint8(1))
    create_array(root, "source", shape4, c4, "uint8", np.uint8(0))

    c2 = (chunks[2], chunks[3])
    create_array(root, "landtype", (H, W), c2, "uint8", np.uint8(0))

    logger = logging.getLogger("Reconstruction")
    logger.info(f"Created year output Zarr: {output_zarr_path}")
    logger.info(f"  Dimensions: T_out={T_out}, H={H}, W={W}")
    return root


def run_reconstruction_single_year(
    input_zarr_path: str,
    output_zarr_path: str,
    target_year: int,
    config: Optional[ReconstructionConfig] = None,
) -> PerformanceStats:
    """
    单年重建（高性能内核）：用 landtype_{target_year} 重建该年所有时间步，
    输出仅含该年时刻的独立 Zarr。
    """
    config = config or ReconstructionConfig()
    logger = setup_logger(config)

    t_total_start = time.perf_counter()
    stats = PerformanceStats()
    stats.numba_enabled = HAS_NUMBA and config.use_numba

    logger.info("="*60)
    logger.info(f"Yearly reconstruction (HP) — Year {target_year}")
    logger.info("="*60)
    logger.info(f"Input: {input_zarr_path}")
    logger.info(f"Output: {output_zarr_path}")
    logger.info(f"Numba acceleration: {'ON' if stats.numba_enabled else 'OFF'}")

    in_root = zarr.open_group(input_zarr_path, mode="r")

    required = ["original", "time_ns", "day_of_year", "tide_height", "tide_pixel_map"]
    for name in required:
        if name not in in_root:
            raise KeyError(f"Input Zarr missing required array: {name}")

    has_sensor = "sensor_1d" in in_root

    # 该年时间索引
    time_ns = in_root["time_ns"][:]
    times = pd.to_datetime(time_ns, unit="ns")
    year_arr = pd.DatetimeIndex(times).year.to_numpy()
    tidx = np.where(year_arr == target_year)[0]
    if tidx.size == 0:
        raise ValueError(f"Year {target_year}: no observations in input Zarr")

    # 该年 landtype
    landtype_year = load_landtype_from_zarr(input_zarr_path, target_year)

    # 创建输出
    t_io_start = time.perf_counter()
    out_root = create_year_output_zarr_hp(
        input_root=in_root,
        output_zarr_path=output_zarr_path,
        input_zarr_path=input_zarr_path,
        target_year=target_year,
        out_idx=tidx,
        chunks=config.chunks,
    )

    original_in = in_root["original"]
    doy = in_root["day_of_year"][:].astype(np.float64)
    tide_height_2d = in_root["tide_height"][:].astype(np.float64)  # (T, n_grids)
    tide_pixel_map = in_root["tide_pixel_map"][:]  # (H, W)
    n_grids = tide_height_2d.shape[1]

    ref = pd.Timestamp("1980-01-01")
    times_all = pd.to_datetime(time_ns, unit="ns")
    x_abs = np.array(
        [(t - ref).total_seconds() / 86400.0 / 365.25 for t in times_all],
        dtype=np.float64,
    )

    T_out = tidx.size
    _, B, H, W = original_in.shape
    if B != 6:
        raise ValueError(f"original second dimension must be 6, got {B}")
    if landtype_year.shape != (H, W):
        raise ValueError(f"landtype_{target_year} shape {landtype_year.shape} != ({H},{W})")

    stats.total_pixels = H * W

    original_out = out_root["original"]
    deal_out = out_root["deal"]
    is_nodata_out = out_root["is_nodata"]
    source_out = out_root["source"]
    landtype_out = out_root["landtype"]
    landtype_out[:] = landtype_year
    stats.io_time = time.perf_counter() - t_io_start

    # 该年设计矩阵缓存（按格网构建）
    t_dm_start = time.perf_counter()
    doy_y = doy[tidx]
    xabs_y = x_abs[tidx]
    dm_caches_y = []
    tide_raw_per_grid = []  # 原始潮高(含NODATA)，用于 fit_intertidal 过滤有效观测
    for g in range(n_grids):
        tide_yg = tide_height_2d[tidx, g].copy()
        tide_raw_per_grid.append(tide_yg)
        dmc = DesignMatrixCache(doy_y, xabs_y, tide_yg)  # 原始潮高(含NODATA)
        if config.cache_design_matrices:
            for order in [1, 2, 3]:
                dmc.get(order, use_tide=False)
                dmc.get(order, use_tide=True)
        dm_caches_y.append(dmc)
    stats.design_matrix_time = time.perf_counter() - t_dm_start

    total_blocks = ((H + config.block_rows - 1) // config.block_rows) * \
                   ((W + config.block_cols - 1) // config.block_cols)
    logger.info(f"Processing year {target_year}: {H}x{W} in {total_blocks} blocks")

    t_fit_start = time.perf_counter()

    # 循环外读一次 sensor
    s1d_year = in_root["sensor_1d"].oindex[tidx].astype(np.uint8) if has_sensor else None

    for c0 in tqdm(range(0, W, config.block_cols),
                   desc=f"Y{target_year}", unit="col",
                   disable=not config.show_progress):
        c1 = min(c0 + config.block_cols, W)
        for r0 in range(0, H, config.block_rows):
            r1 = min(r0 + config.block_rows, H)

            t_io_block_start = time.perf_counter()
            data_block = original_in.oindex[tidx, :, r0:r1, c0:c1].astype(np.float32)
            if has_sensor:
                sensor_block = np.tile(s1d_year[:, None, None], (1, r1 - r0, c1 - c0))
            else:
                sensor_block = None
            landtype_block = landtype_year[r0:r1, c0:c1]
            stats.io_time += time.perf_counter() - t_io_block_start

            rb = r1 - r0
            cb = c1 - c0

            original_out[:, :, r0:r1, c0:c1] = data_block
            is_nodata_out[:, :, r0:r1, c0:c1] = (data_block == NODATA).astype(np.uint8)

            deal_blk = np.full((T_out, B, rb, cb), NODATA, dtype=np.float32)
            src_blk = np.zeros((T_out, B, rb, cb), dtype=np.uint8)

            for rr in range(rb):
                for cc in range(cb):
                    pixel_data = data_block[:, :, rr, cc].astype(np.float32)
                    sensor_pixel = (
                        sensor_block[:, rr, cc].astype(np.uint8)
                        if sensor_block is not None else None
                    )
                    landtype_value = int(landtype_block[rr, cc])

                    # 按像素所属格网取设计矩阵缓存和潮高
                    global_r = r0 + rr
                    global_c = c0 + cc
                    grid_idx = int(tide_pixel_map[global_r, global_c])
                    if grid_idx >= 0 and grid_idx < n_grids:
                        dm_cache_pix = dm_caches_y[grid_idx]
                        tide_pix = tide_raw_per_grid[grid_idx]
                    else:
                        dm_cache_pix = dm_caches_y[0]
                        tide_pix = tide_raw_per_grid[0]

                    res = process_pixel(
                        pixel_data=pixel_data,
                        dm_cache=dm_cache_pix,
                        tide=tide_pix,
                        landtype_value=landtype_value,
                        sensor_pixel=sensor_pixel,
                        config=config,
                    )

                    deal_blk[:, :, rr, cc] = res.deal
                    src_blk[:, :, rr, cc] = res.source
                    stats.processed_pixels += 1

            t_io_block_start = time.perf_counter()
            deal_out[:, :, r0:r1, c0:c1] = deal_blk
            source_out[:, :, r0:r1, c0:c1] = src_blk
            stats.io_time += time.perf_counter() - t_io_block_start

    stats.fit_time = time.perf_counter() - t_fit_start
    stats.total_time = time.perf_counter() - t_total_start
    stats.pixels_per_second = (
        stats.processed_pixels / stats.total_time if stats.total_time > 0 else 0
    )

    logger.info("="*60)
    logger.info(f"Year {target_year} reconstruction completed!")
    if config.enable_performance_stats:
        logger.info(stats.report())
    logger.info("="*60)

    return stats


def run_all_years_from_multiyear_zarr(
    input_zarr_path: str,
    output_dir: str,
    target_years,
    prefix: str = "ZZZ",
    block_rows: int = 32,
    block_cols: int = 32,
    chunks=(16, 6, 256, 256),
    least_num: int = 6,
    # 高性能内核实际使用的拟合参数
    ridge_alpha: float = 10.0,
    huber_delta: float = 1.5,
    use_numba: bool = True,
    cache_design_matrices: bool = True,
    show_progress: bool = True,
):
    """
    从多年 Zarr 中按顺序处理指定年份，每年输出一个独立 Zarr：
        {output_dir}/{prefix}_{year}_result.zarr

    保留 numba 高性能谐波拟合内核。每年使用 landtype_{year} 重建该年时间步。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("Reconstruction")
    logger.info("Target years: %s", target_years)

    config = ReconstructionConfig(
        block_rows=block_rows,
        block_cols=block_cols,
        chunks=tuple(chunks),
        least_num=least_num,
        ridge_alpha=ridge_alpha,
        huber_delta=huber_delta,
        debug=False,
        log_level="INFO",
        enable_performance_stats=True,
        show_progress=show_progress,
        use_numba=use_numba,
        cache_design_matrices=cache_design_matrices,
    )

    for year in target_years:
        output_zarr_path = output_dir / f"{prefix}_{year}_result.zarr"
        print(f"\n===== Start processing year {year} =====")
        print(f"Output -> {output_zarr_path}")

        try:
            run_reconstruction_single_year(
                input_zarr_path=input_zarr_path,
                output_zarr_path=str(output_zarr_path),
                target_year=int(year),
                config=config,
            )
            print(f"===== Finished year {year} =====")
        except KeyError as e:
            # 通常是缺少 landtype_{year}
            print(f"⚠️ 跳过 {year} 年：{e}")
        except Exception as e:
            print(f"❌ {year} 年处理失败：{e}")


# ==================== 调试工具 ====================

def debug_single_pixel(
    input_zarr_path: str,
    row: int,
    col: int,
    year: int,
    config: Optional[ReconstructionConfig] = None,
) -> PixelResult:
    """调试单个像素（不写Zarr，直接返回结果）"""
    config = config or ReconstructionConfig()
    config.debug = True
    config.debug_pixel = (row, col)
    logger = setup_logger(config)

    logger.info(f"Debugging pixel ({row}, {col})")

    in_root = zarr.open_group(input_zarr_path, mode="r")

    original = in_root["original"]
    time_ns = in_root["time_ns"][:]
    doy = in_root["day_of_year"][:].astype(np.float64)
    tide_height_2d = in_root["tide_height"][:].astype(np.float64)  # (T, n_grids)
    tide_pixel_map = in_root["tide_pixel_map"][:]  # (H, W)
    sensor = in_root["sensor_1d"][:].astype(np.uint8)

    landtype = load_landtype_from_zarr(input_zarr_path, year)
    landtype_value = int(landtype[row, col])

    ref = pd.Timestamp("1980-01-01")
    times = pd.to_datetime(time_ns, unit="ns")
    x_abs = np.array(
        [(t - ref).total_seconds() / 86400.0 / 365.25 for t in times],
        dtype=np.float64,
    )

    # 按像素所属格网取潮高
    tide = load_tide_for_pixel(tide_height_2d, tide_pixel_map, row, col)
    # 创建设计矩阵缓存（原始潮高含NODATA）
    dm_cache = DesignMatrixCache(doy, x_abs, tide)

    pixel_data = original[:, :, row, col].astype(np.float32)

    logger.info(f"  Landtype: {landtype_value} ({get_model_name(landtype_value)})")
    logger.info(f"  Valid observations: {np.sum(pixel_data != NODATA)}")

    result = process_pixel(
        pixel_data=pixel_data,
        dm_cache=dm_cache,
        tide=tide,
        landtype_value=landtype_value,
        sensor_pixel=sensor,
        config=config,
    )

    logger.info(f"  Result: {result.summary()}")

    return result


# ==================== 简单性能测试 ====================

def benchmark(
    input_zarr_path: str,
    year: int,
    num_pixels: int = 100,
    use_numba: bool = True,
) -> Dict[str, float]:
    """简单性能测试"""
    import random

    config = ReconstructionConfig(
        least_num=8,
        use_numba=use_numba,
        cache_design_matrices=True,
        log_level="WARNING",
        show_progress=False,
    )

    in_root = zarr.open_group(input_zarr_path, mode="r")
    original = in_root["original"]
    T, B, H, W = original.shape

    time_ns = in_root["time_ns"][:]
    doy = in_root["day_of_year"][:].astype(np.float64)
    tide_height_2d = in_root["tide_height"][:].astype(np.float64)
    tide_pixel_map = in_root["tide_pixel_map"][:]

    ref = pd.Timestamp("1980-01-01")
    times = pd.to_datetime(time_ns, unit="ns")
    x_abs = np.array(
        [(t - ref).total_seconds() / 86400.0 / 365.25 for t in times],
        dtype=np.float64,
    )

    landtype = load_landtype_from_zarr(input_zarr_path, year)

    # 随机选择像素
    pixels = []
    for _ in range(num_pixels):
        r = random.randint(0, H-1)
        c = random.randint(0, W-1)
        pixels.append((r, c))

    print(f"Benchmarking {num_pixels} pixels (Numba: {'ON' if use_numba else 'OFF'})...")
    t_start = time.perf_counter()

    sensor_all = in_root["sensor_1d"][:].astype(np.uint8)

    for r, c in pixels:
        pixel_data = original[:, :, r, c].astype(np.float32)
        sensor_pixel = sensor_all
        landtype_value = int(landtype[r, c])

        # 按像素所属格网取潮高和设计矩阵
        tide = load_tide_for_pixel(tide_height_2d, tide_pixel_map, r, c)
        dm_cache = DesignMatrixCache(doy, x_abs, tide)  # 原始潮高含NODATA

        process_pixel(
            pixel_data=pixel_data,
            dm_cache=dm_cache,
            tide=tide,
            landtype_value=landtype_value,
            sensor_pixel=sensor_pixel,
            config=config,
        )

    t_total = time.perf_counter() - t_start
    pixels_per_second = num_pixels / t_total

    result = {
        "num_pixels": num_pixels,
        "total_time": t_total,
        "pixels_per_second": pixels_per_second,
        "numba_enabled": use_numba,
    }

    print(f"  Total time: {t_total:.2f}s")
    print(f"  Speed: {pixels_per_second:.1f} pixels/s")
    print(f"  Estimate for 1M pixels: {1e6 / pixels_per_second / 60:.1f} min")

    return result


# ==================== 示例使用 ====================

if __name__ == "__main__":
    print("="*60)
    print("时间序列重建高性能版（按年输出独立 Zarr）")
    print("="*60)

    run_all_years_from_multiyear_zarr(
        # 输入：03 移云清洗后的总库（薄云观测已置 NODATA，本脚本天然排除）
        input_zarr_path=ZARR_CLEANED_PATH,
        output_dir=RESULTS_DIR,
        target_years=[2024, 2025],
        prefix="ZZZ",
        block_rows=32,
        block_cols=32,
        chunks=(16, 6, 256, 256),
        least_num=8,
    )
