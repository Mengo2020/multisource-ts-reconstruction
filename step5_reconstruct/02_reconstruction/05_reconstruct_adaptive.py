# -*- coding: utf-8 -*-
"""
05 时间序列重建 —— 对抗观测不规则导致的伪厚云（自适应鲁棒拟合）

基于 04 内核，新增自适应分支：
  - 观测分布规则（irregularity ≤ threshold） → OLS（保精度）
  - 观测分布不规则（irregularity > threshold）→ Huber + Ridge（抗过拟合，防伪厚云）

触发器采用论文单一连续指标：
  irregularity = std(Δdate) / mean(Δdate)，其中 Δdate = 相邻有效观测间隔（天）
  参考：Evaluating the impacts of models, data density and irregularity
        on reconstructing and forecasting dense Landsat time series
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict
import logging
import time

import numpy as np
import pandas as pd
import zarr
from tqdm import tqdm

# 复用 04 的内核
import importlib.util
import sys


def _load_module_04():
    """从同目录加载 04 模块（文件名以数字开头，不能直接 import）。"""
    here = Path(__file__).resolve().parent
    p04 = here / "04_reconstruct_harmonic.py"
    spec = importlib.util.spec_from_file_location("recon04", str(p04))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["recon04"] = mod
    spec.loader.exec_module(mod)
    return mod


M04 = _load_module_04()

# 从 04 复用
ReconstructionConfig = M04.ReconstructionConfig
DesignMatrixCache = M04.DesignMatrixCache
load_landtype_from_zarr = M04.load_landtype_from_zarr
get_model_name = M04.get_model_name
NODATA = M04.NODATA
BAND_NAMES = M04.BAND_NAMES
HAS_NUMBA = M04.HAS_NUMBA

# 04 的拟合函数（OLS = solve_ridge_wls with alpha=0；Huber+Ridge = huber_ridge_irls）
solve_ridge_wls = M04.solve_ridge_wls
huber_ridge_irls = M04.huber_ridge_irls
sensor_to_weight = M04.sensor_to_weight
build_harmonic_design = M04.build_harmonic_design


# ==================== 配置路径（与 04 一致） ====================
FC_HERE = Path(__file__).resolve().parent
if str(FC_HERE.parent) not in sys.path:
    sys.path.insert(0, str(FC_HERE.parent))
from config import ZARR_CLEANED_PATH, RESULTS_ADAPTIVE_DIR  # noqa: E402


# ==================== 自适应配置 ====================

@dataclass
class AdaptiveConfig:
    """自适应鲁棒拟合参数。

    触发器：irregularity = std(Δdate) / mean(Δdate)
      规则（≤ threshold）→ OLS；不规则（> threshold）→ Huber+Ridge。
    仅对陆地(landtype=1)和潮间带(landtype=0)生效；
    永久水体(landtype=2)固定大 α Ridge（与 04 一致）。

    """
    # ── 不规则度阈值 ──
    irregularity_threshold: float = 2.5   # > 此值判为不规则 → Huber+Ridge

    # ── 拟合参数 ──
    ridge_alpha_irregular: float = 10   # 不规则像元的 Ridge α 
    ridge_alpha_regular: float = 1      # 规则像元的极小 α 
    ridge_alpha_water: float = 10.0       # 永久水体强制大 α
    huber_delta: float = 1.5              # Huber δ

    # 是否对不规则像元用 Huber（True：Huber+Ridge；False：仅 Ridge）
    use_huber_for_irregular: bool = True

    # ── 其余沿用 04 ──
    least_num: int = 6
    block_rows: int = 32
    block_cols: int = 32
    chunks: Tuple[int, int, int, int] = (16, 6, 256, 256)


# ==================== 触发器 ====================

def compute_irregularity(
    valid_mask_2d: np.ndarray,
    doy: np.ndarray,
    config: AdaptiveConfig,
) -> Tuple[np.ndarray, Dict]:
    """
    对一个像元的各波段，用 irregularity 指标判定是否"观测不规则"。

    irregularity = std(Δdate) / mean(Δdate)
      其中 Δdate = 相邻有效观测的 day_of_year 间隔（天）
      参考论文：Evaluating the impacts of models, data density and irregularity
               on reconstructing and forecasting dense Landsat time series

    规则（irregularity ≤ threshold）→ OLS
    不规则（irregularity > threshold）→ Huber+Ridge

    参数
    ----
    valid_mask_2d : (T, B) bool，该像元各时刻各波段是否有效
    doy           : (T,) float/int，各时刻的年内日序（day-of-year，1-366）
    config        : AdaptiveConfig

    返回
    ----
    irregular : (B,) bool，各波段是否不规则
    stats     : dict，含 n_valid / irregularity（逐波段）
    """
    T, B = valid_mask_2d.shape

    irregular = np.zeros(B, dtype=bool)
    stats = {"n_valid": np.zeros(B, dtype=int),
             "irregularity": np.zeros(B, dtype=np.float64)}

    for b in range(B):
        v = valid_mask_2d[:, b]
        n_valid = int(v.sum())
        stats["n_valid"][b] = n_valid

        if n_valid < 2:
            # 观测太少，无法计算 gap 分布 → 强制不规则
            irregular[b] = True
            continue

        # 计算 irregularity = std(Δdate) / mean(Δdate)
        # doy 在年内单调，v 选中后仍单调，无需再 sort
        doy_valid = doy[v].astype(np.float64)
        diffs = np.diff(doy_valid)  # 相邻观测间隔（天）
        mean_gap = float(np.mean(diffs))
        if mean_gap == 0:
            irregularity_val = 999.0  # 所有观测在同一天 → 高度不规则
        else:
            irregularity_val = float(np.std(diffs)) / mean_gap

        stats["irregularity"][b] = irregularity_val

        # 主规则：irregularity > threshold → 不规则
        irregular[b] = irregularity_val > config.irregularity_threshold

    return irregular, stats


# ==================== 自适应拟合 ====================

def fit_band_adaptive(
    y: np.ndarray,
    valid_mask: np.ndarray,
    use_tide: bool,
    dm_cache: DesignMatrixCache,
    sensor_arr: Optional[np.ndarray],
    irregular: bool,
    config: AdaptiveConfig,
    least_num: int,
    model_name: str = "land",
    tide: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """
    单波段自适应拟合。

    永久水体(water)   → 完全复用 04 逻辑：固定 1 阶 + Huber+Ridge
    irregular=True    → Huber+Ridge（与 04 一致）
    irregular=False   → 极小 α 的 Ridge（≈ OLS，保精度 + 数值稳定）

    潮间带(use_tide=True) 训练集剔除 tide=NODATA 行，与 04 fit_intertidal 保持一致。
    """
    T = len(y)
    pred = np.full(T, np.nan, dtype=np.float32)

    # 潮间带：与 04 fit_intertidal 一致 —— 剔除 tide=NODATA 行；有效潮位不足则回退无潮位拟合
    use_tide_eff = use_tide
    if use_tide and tide is not None:
        valid_tide = valid_mask & (tide != float(NODATA))
        if int(valid_tide.sum()) >= least_num:
            train_idx = np.where(valid_tide)[0]
        else:
            train_idx = np.where(valid_mask)[0]
            use_tide_eff = False
    else:
        train_idx = np.where(valid_mask)[0]
    n_valid = train_idx.size
    order = M04.pick_order(n_valid, least_num)

    if order == 0:
        valid_all = y[valid_mask].astype(np.float64)
        fill_val = float(np.median(valid_all)) if valid_all.size else 0.0
        pred.fill(fill_val)
        return np.round(pred, 4).astype(np.float32), 0

    # 取设计矩阵（按阶数与是否潮位）
    X, _ = dm_cache.get(order=order, use_tide=use_tide_eff)
    X_train = X[train_idx]
    y_train = y[train_idx]

    if sensor_arr is None:
        base_w = np.ones(train_idx.size, dtype=np.float64)
    else:
        base_w = sensor_to_weight(sensor_arr[train_idx])

    if model_name == "water":
        # 永久水体：完全复用 04 逻辑 —— 固定 1 阶谐波 + Huber+Ridge
        order = 1
        X_water, _ = dm_cache.get(order=order, use_tide=False)
        X_train = X_water[train_idx]
        y_train = y[train_idx]

        if sensor_arr is None:
            base_w = np.ones(train_idx.size, dtype=np.float64)
        else:
            base_w = sensor_to_weight(sensor_arr[train_idx])

        beta = huber_ridge_irls(X_train, y_train, base_w=base_w,
                                alpha=config.ridge_alpha_water,
                                delta=config.huber_delta)
        pred = X_water @ beta
        return np.round(pred, 4).astype(np.float32), order

    elif irregular:
        # 不规则：Huber + Ridge（与 04 默认一致）
        if config.use_huber_for_irregular:
            beta = huber_ridge_irls(
                X_train, y_train,
                base_w=base_w,
                alpha=config.ridge_alpha_irregular,
                delta=config.huber_delta,
            )
        else:
            beta = solve_ridge_wls(X_train, y_train, w=base_w,
                                   alpha=config.ridge_alpha_irregular)
    else:
        # 规则：极小 α 的 Ridge（≈ OLS）
        beta = solve_ridge_wls(X_train, y_train, w=base_w,
                               alpha=config.ridge_alpha_regular)

    pred = X @ beta
    return np.round(pred, 4).astype(np.float32), order

def process_pixel_adaptive(
    pixel_data: np.ndarray,
    dm_cache: DesignMatrixCache,
    tide: np.ndarray,
    landtype_value: int,
    doy: np.ndarray,
    sensor_pixel: Optional[np.ndarray],
    config: AdaptiveConfig,
    base04_config: ReconstructionConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    单像元自适应重建。

    返回 (deal (T,B), source (T,B), irregular (B,), stats dict)
    stats 包含 n_valid / irregularity（各 B 元素），便于上层审计分布。
    water 像元各字段置零（不参与分位数计算）。
    """
    T, B = pixel_data.shape
    deal = np.full((T, B), NODATA, dtype=np.float32)
    source = np.zeros((T, B), dtype=np.uint8)

    model_name = get_model_name(landtype_value)
    use_tide = (model_name == "intertidal")

    # 有效观测
    valid_2d = (pixel_data != NODATA)
    # 水体走固定 Ridge(10)，与 irregularity 无关，跳过触发器计算
    if model_name == "water":
        irregular = np.zeros(B, dtype=bool)
        stats = {"n_valid": valid_2d.sum(axis=0).astype(int),
                 "irregularity": np.zeros(B, dtype=np.float64)}
    else:
        irregular, stats = compute_irregularity(valid_2d, doy, config)

    for b in range(B):
        y = pixel_data[:, b].astype(np.float64)
        valid_mask = y != NODATA
        keep = valid_mask.copy()

        band_pred, order = fit_band_adaptive(
            y, valid_mask, use_tide, dm_cache,
            sensor_pixel, bool(irregular[b]), config, base04_config.least_num,
            model_name=model_name,
            tide=tide,
        )
        deal[:, b] = band_pred
        source[:, b] = np.where(keep, 0, 2).astype(np.uint8)

    return deal, source, irregular.astype(np.uint8), stats


# ==================== 单年自适应重建 ====================

def run_adaptive_single_year(
    input_zarr_path: str,
    output_zarr_path: str,
    target_year: int,
    config: Optional[AdaptiveConfig] = None,
) -> Dict:
    """
    单年自适应重建：landtype 分策略 + 自适应 OLS/Huber+Ridge。
    输出结构同 04，新增 irregular_mask (6,H,W)（静态，不沿 T 广播）。
    """
    config = config or AdaptiveConfig()
    base04_config = ReconstructionConfig(
        block_rows=config.block_rows,
        block_cols=config.block_cols,
        chunks=config.chunks,
        least_num=config.least_num,
        ridge_alpha=config.ridge_alpha_irregular,
        huber_delta=config.huber_delta,
    )
    logger = logging.getLogger("AdaptiveRecon")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    t0 = time.perf_counter()
    logger.info(f"===== Adaptive reconstruction — Year {target_year} =====")

    in_root = zarr.open_group(input_zarr_path, mode="r")
    for name in ["original", "time_ns", "day_of_year", "tide_height", "tide_pixel_map"]:
        if name not in in_root:
            raise KeyError(f"Input Zarr missing: {name}")

    has_sensor = "sensor_1d" in in_root

    # 时间
    time_ns = in_root["time_ns"][:]
    times = pd.to_datetime(time_ns, unit="ns")
    year_arr = pd.DatetimeIndex(times).year.to_numpy()
    tidx = np.where(year_arr == target_year)[0]
    if tidx.size == 0:
        raise ValueError(f"Year {target_year}: no observations")

    landtype_year = load_landtype_from_zarr(input_zarr_path, target_year)

    original_in = in_root["original"]
    doy = in_root["day_of_year"][:].astype(np.float64)
    tide_height = in_root["tide_height"][:].astype(np.float64)   # (T, n_grids)
    tide_pixel_map = in_root["tide_pixel_map"][:].astype(np.int32)  # (H, W)

    ref = pd.Timestamp("1980-01-01")
    times_all = pd.to_datetime(time_ns, unit="ns")
    x_abs = np.array([(t - ref).total_seconds() / 86400.0 / 365.25 for t in times_all], dtype=np.float64)

    T_out = tidx.size
    _, B, H, W = original_in.shape
    assert B == 6
    assert landtype_year.shape == (H, W)

    # 设计矩阵缓存（该年，按格网构建，与 04 单年重建一致）
    doy_y = doy[tidx]
    xabs_y = x_abs[tidx]
    n_grids = tide_height.shape[1]
    tide_raw_per_grid = [tide_height[tidx, g].copy() for g in range(n_grids)]
    dm_caches_y = [DesignMatrixCache(doy_y, xabs_y, tg) for tg in tide_raw_per_grid]
    for dmc in dm_caches_y:
        for order in [1, 2, 3]:
            dmc.get(order, use_tide=False)
            dmc.get(order, use_tide=True)

    # 创建输出（结构同 04 单年输出，加 irregular_mask）
    out_root = zarr.open_group(output_zarr_path, mode="w")
    out_root.attrs.update({
        "schema_version": "5.0-adaptive",
        "band_names": in_root.attrs.get("band_names", BAND_NAMES),
        "nodata": float(in_root.attrs.get("nodata", NODATA)),
        "crs": in_root.attrs.get("crs"),
        "transform": in_root.attrs.get("transform"),
        "source_multiyear_zarr": input_zarr_path,
        "target_year": int(target_year),
        "method": "adaptive OLS/Huber+Ridge, triggered by irregularity = std(Δdate)/mean(Δdate)",
        "trigger_thresholds": {
            "irregularity_threshold": config.irregularity_threshold,
        },
        "irregular_mask_shape": "(6, H, W)  # static per pixel-band, not broadcast along T",
        "ridge_alpha_irregular": config.ridge_alpha_irregular,
        "ridge_alpha_regular": config.ridge_alpha_regular,
        "ridge_alpha_water": config.ridge_alpha_water,
        "huber_delta": config.huber_delta,
    })

    def carray(name, shape, chunks, dtype, fill):
        if name in out_root:
            del out_root[name]
        return out_root.create_array(name=name, shape=shape, chunks=chunks,
                                     dtype=dtype, fill_value=fill)

    # 1D 坐标
    carray("time_ns", (T_out,), (min(T_out, 1024),), "int64", 0)[:] = in_root["time_ns"][tidx]
    carray("day_of_year", (T_out,), (min(T_out, 1024),), "int16", 0)[:] = in_root["day_of_year"][tidx]
    carray("tide_height", (T_out, n_grids), (min(T_out, 1024), n_grids), "float32", NODATA)[:] = in_root["tide_height"][tidx]
    carray("tide_pixel_map", (H, W), (min(H, 8192), min(W, 8192)), "int32", -1)[:] = in_root["tide_pixel_map"][:]
    carray("band_id", (6,), (6,), "uint8", 0)[:] = in_root["band_id"][:]
    carray("row", (H,), (min(H, 8192),), "int32", 0)[:] = in_root["row"][:]
    carray("col", (W,), (min(W, 8192),), "int32", 0)[:] = in_root["col"][:]
    if "sensor_1d" in in_root:
        carray("sensor_1d", (T_out,), (min(T_out, 1024),), "uint8", 0)[:] = in_root["sensor_1d"][tidx]

    c4 = config.chunks
    shape4 = (T_out, 6, H, W)
    z_orig = carray("original", shape4, c4, "float32", NODATA)
    z_deal = carray("deal", shape4, c4, "float32", NODATA)
    z_isn = carray("is_nodata", shape4, c4, "uint8", 1)
    z_src = carray("source", shape4, c4, "uint8", 0)
    # irregular_mask 形状 (6,H,W)：每像元-波段的静态不规则标记（不再沿 T 冗余广播）
    z_irr = carray("irregular_mask", (6, H, W), (c4[1], c4[2], c4[3]), "uint8", 0)
    z_lt = carray("landtype", (H, W), (c4[2], c4[3]), "uint8", 0)
    z_lt[:] = landtype_year

    total_blocks = ((H + config.block_rows - 1) // config.block_rows) * \
                   ((W + config.block_cols - 1) // config.block_cols)
    logger.info(f"Processing {H}x{W} in {total_blocks} blocks")

    n_irregular_total = 0
    n_processed = 0
    irregularity_accum: list = []   # [(B,) × n_pixels]，末了打印分位数

    for c0 in tqdm(range(0, W, config.block_cols), desc=f"Y{target_year}", unit="col"):
        c1 = min(c0 + config.block_cols, W)
        for r0 in range(0, H, config.block_rows):
            r1 = min(r0 + config.block_rows, H)

            data_block = original_in.oindex[tidx, :, r0:r1, c0:c1].astype(np.float32)
            if has_sensor:
                s1d = in_root["sensor_1d"].oindex[tidx].astype(np.uint8)
                sensor_block = np.tile(s1d[:, None, None], (1, r1 - r0, c1 - c0))
            else:
                sensor_block = None
            lt_block = landtype_year[r0:r1, c0:c1]

            rb, cb = r1 - r0, c1 - c0
            z_orig[:, :, r0:r1, c0:c1] = data_block
            z_isn[:, :, r0:r1, c0:c1] = (data_block == NODATA).astype(np.uint8)

            deal_blk = np.full((T_out, B, rb, cb), NODATA, dtype=np.float32)
            src_blk = np.zeros((T_out, B, rb, cb), dtype=np.uint8)
            irr_blk = np.zeros((B, rb, cb), dtype=np.uint8)

            for rr in range(rb):
                for cc in range(cb):
                    pixel_data = data_block[:, :, rr, cc].astype(np.float32)
                    sp = sensor_block[:, rr, cc].astype(np.uint8) if sensor_block is not None else None
                    lt_v = int(lt_block[rr, cc])

                    # 按像素所属格网取设计矩阵缓存与潮位（与 04 单年重建一致）
                    global_r = r0 + rr
                    global_c = c0 + cc
                    grid_idx = int(tide_pixel_map[global_r, global_c])
                    if grid_idx >= 0 and grid_idx < n_grids:
                        dm_cache_pix = dm_caches_y[grid_idx]
                        tide_pix = tide_raw_per_grid[grid_idx]
                    else:
                        dm_cache_pix = dm_caches_y[0]
                        tide_pix = tide_raw_per_grid[0]

                    d, s, irr, st = process_pixel_adaptive(
                        pixel_data, dm_cache_pix, tide_pix, lt_v, doy_y, sp, config, base04_config,
                    )
                    deal_blk[:, :, rr, cc] = d
                    src_blk[:, :, rr, cc] = s
                    irr_blk[:, rr, cc] = irr
                    # 累计统计（water 像元 st 字段全 0，不影响陆地/潮间带的分位估计）
                    irregularity_accum.append(st["irregularity"])
                    n_irregular_total += int(irr.sum())
                    n_processed += B

            z_deal[:, :, r0:r1, c0:c1] = deal_blk
            z_src[:, :, r0:r1, c0:c1] = src_blk
            z_irr[:, r0:r1, c0:c1] = irr_blk

    elapsed = time.perf_counter() - t0
    irregular_ratio = n_irregular_total / max(n_processed, 1)
    logger.info(f"Done. irregular band-pixels: {n_irregular_total}/{n_processed} ({irregular_ratio*100:.1f}%)")
    logger.info(f"Elapsed: {elapsed:.1f}s")

    # 审计：irregularity 分位数（water 像元字段全 0，自动落到 p0，
    # 不影响陆地/潮间带的分位观察）
    if irregularity_accum:
        irr_all = np.concatenate(irregularity_accum)
        p = np.percentile(irr_all, [50, 75, 90, 95, 99]).tolist()
        logger.info(
            f"irregularity 分位（含 water=0）: "
            f"p50={p[0]:.2f} p75={p[1]:.2f} p90={p[2]:.2f} p95={p[3]:.2f} p99={p[4]:.2f}"
        )
        # 仅陆地/潮间带：过滤 water 置零样本
        irr_land = irr_all[irr_all > 0]
        if irr_land.size:
            p2 = np.percentile(irr_land, [50, 75, 90, 95, 99]).tolist()
            logger.info(
                f"  └ 仅陆/潮（n={irr_land.size}）: "
                f"p50={p2[0]:.2f} p75={p2[1]:.2f} p90={p2[2]:.2f} "
                f"p95={p2[3]:.2f} p99={p2[4]:.2f}"
            )

    return {
        "year": target_year,
        "irregular_count": n_irregular_total,
        "irregular_ratio": irregular_ratio,
        "elapsed_s": elapsed,
    }


def run_adaptive_all_years(
    input_zarr_path: str,
    output_dir: str,
    target_years,
    prefix: str = "AAA",
    config: Optional[AdaptiveConfig] = None,
):
    """逐年自适应重建，每年输出一个 zarr。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = config or AdaptiveConfig()
    for year in target_years:
        out = output_dir / f"{prefix}_{year}_result.zarr"
        print(f"\n===== Start year {year} → {out} =====")
        try:
            run_adaptive_single_year(input_zarr_path, str(out), int(year), config)
        except Exception as e:
            print(f"❌ {year} failed: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("自适应鲁棒拟合重建（对抗观测不规则导致的伪厚云）")
    print("=" * 60)

    cfg = AdaptiveConfig(
        irregularity_threshold=2.5,
        ridge_alpha_irregular=10.0,
        ridge_alpha_regular=0.1,
        ridge_alpha_water=10.0,
        huber_delta=1.5,
        use_huber_for_irregular=True,
    )

    run_adaptive_all_years(
        # 输入：03 移云清洗后的总库（薄云观测已置 NODATA）；输出：对抗不规则观测结果目录
        input_zarr_path=ZARR_CLEANED_PATH,
        output_dir=RESULTS_ADAPTIVE_DIR,
        target_years=[2024, 2025],
        prefix="ZZZ",
        config=cfg,
    )
