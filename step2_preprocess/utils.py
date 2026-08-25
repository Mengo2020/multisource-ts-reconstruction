# -*- coding: utf-8 -*-
"""
02数据预处理 - 通用工具函数
重构版：支持直接从原始影像读取处理
"""
import os
import re
import numpy as np
import rasterio
from rasterio.windows import from_bounds, Window
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Tuple, Optional


def get_date_list(input_dir: str, pattern: str = r"(\d{8})") -> List[str]:
    """获取目录下所有日期文件"""
    dates = set()
    for fname in os.listdir(input_dir):
        if fname.endswith(".tif"):
            m = re.search(pattern, fname)
            if m:
                dates.add(m.group(1))
    return sorted(list(dates))


def get_files_by_date(input_dir: str) -> Dict[str, str]:
    """获取目录下的文件，按日期索引"""
    files_by_date = {}
    for fname in os.listdir(input_dir):
        if fname.endswith(".tif"):
            m = re.search(r"(\d{8})", fname)
            if m:
                date_str = m.group(1)
                files_by_date[date_str] = os.path.join(input_dir, fname)
    return files_by_date


def load_raw_and_process(
    raw_path: str,
    roi_bbox: Dict,
    process_func=None,
    **kwargs
) -> Tuple[Optional[np.ndarray], Optional[Dict], Optional[str]]:
    """
    从原始影像加载并处理（不保存中间文件）
    参数：
        raw_path: 原始影像路径
        roi_bbox: ROI范围
        process_func: 处理函数，参数为(data, **kwargs)
        **kwargs: 传给process_func的其他参数
    返回：
        (处理后数据, profile, 错误信息)，错误信息为None表示成功
    """
    try:
        with rasterio.open(raw_path) as src:
            # 计算ROI窗口
            window = from_bounds(
                roi_bbox["left"], roi_bbox["bottom"],
                roi_bbox["right"], roi_bbox["top"],
                src.transform
            ).round_lengths().round_offsets()

            window = Window(
                max(0, window.col_off), max(0, window.row_off),
                min(window.width, src.width - window.col_off),
                min(window.height, src.height - window.row_off)
            )

            if window.width <= 0 or window.height <= 0:
                return None, None, "无重叠区域"

            data = src.read(window=window).astype(np.float32)
            # 获取ROI对应的元信息
            profile = src.profile.copy()
            transform = src.window_transform(window)
            profile.update(height=window.height, width=window.width, transform=transform)

        # 应用处理函数
        if process_func is not None:
            data = process_func(data, **kwargs)

        return data, profile, None

    except Exception as e:
        return None, None, str(e)


def clip_to_roi(src_path: str, dst_path: str, roi_bbox: Dict,
                target_epsg: str = None):
    """裁剪到 ROI 范围（保留用于向后兼容）"""
    with rasterio.open(src_path) as src:
        try:
            window = from_bounds(
                roi_bbox["left"], roi_bbox["bottom"],
                roi_bbox["right"], roi_bbox["top"],
                src.transform
            ).round_lengths().round_offsets()
        except Exception as e:
            print(f"  [WARN] 计算裁剪窗口失败: {e}")
            return False

        window = Window(
            max(0, window.col_off), max(0, window.row_off),
            min(window.width, src.width - window.col_off),
            min(window.height, src.height - window.row_off)
        )

        if window.width <= 0 or window.height <= 0:
            print(f"  [WARN] 无重叠区域")
            return False

        data = src.read(window=window)
        transform = src.window_transform(window)
        profile = src.profile.copy()
        profile.update(height=window.height, width=window.width, transform=transform)
        if target_epsg:
            profile.update(crs=target_epsg)

    with rasterio.open(dst_path, 'w', **profile) as dst:
        dst.write(data)

    return True


def clean_outliers(arr: np.ndarray, min_val: float = 0.0, max_val: float = 1.0) -> np.ndarray:
    """清理异常值，将范围限制在 [min_val, max_val]，nodata/NaN 设为0"""
    arr = arr.astype(np.float32)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = np.clip(arr, min_val, max_val)
    return arr


def apply_s2_offset(arr: np.ndarray, date_str: str, offset_date: str,
                    offset_value: float = 0.1) -> np.ndarray:
    """Sentinel-2 偏移修正（2022-01-25 之后 -0.1）"""
    if date_str >= offset_date:
        arr = np.maximum(arr - offset_value, 0.0)
    return arr


def dilate_mask(arr: np.ndarray, pixels: int = 2) -> np.ndarray:
    """简单的掩膜膨胀（用滑动窗口）"""
    if pixels == 0:
        return arr

    from scipy.ndimage import binary_dilation
    kernel = np.ones((2*pixels+1, 2*pixels+1), dtype=np.uint8)
    invalid_mask = (arr == 0)
    dilated_invalid = binary_dilation(invalid_mask, kernel, iterations=pixels)
    arr[dilated_invalid] = 0
    return arr


def create_nodata_mask_from_raw(raw_path: str, roi_bbox: Dict) -> Optional[np.ndarray]:
    """
    从原始影像生成 nodata 掩膜（直接读取原始影像）
    检测所有波段：任意一个波段是nodata，该像素就是无效
    """
    data, profile, err = load_raw_and_process(raw_path, roi_bbox)
    if data is None:
        return None

    # 检测所有波段：任意一个波段<=0或非有限值，就认为是无效
    nodata_mask = (data <= 0) | (~np.isfinite(data))
    nodata_mask = np.any(nodata_mask, axis=0)
    mask = np.ones_like(data[0], dtype=np.uint8)
    mask[nodata_mask] = 0
    return mask


def create_nodata_mask_from_image(img_path: str, roi_bbox: Dict) -> Optional[np.ndarray]:
    """
    从光学影像生成 nodata 掩膜（保留用于向后兼容）
    检测所有波段：任意一个波段是nodata，该像素就是无效
    """
    return create_nodata_mask_from_raw(img_path, roi_bbox)


def save_mask(mask: np.ndarray, output_path: str, reference_path: str, roi_bbox: Dict):
    """保存掩膜，使用参考影像的元信息"""
    with rasterio.open(reference_path) as src:
        try:
            window = from_bounds(
                roi_bbox["left"], roi_bbox["bottom"],
                roi_bbox["right"], roi_bbox["top"],
                src.transform
            ).round_lengths().round_offsets()
        except Exception:
            return False

        window = Window(
            max(0, window.col_off), max(0, window.row_off),
            min(window.width, src.width - window.col_off),
            min(window.height, src.height - window.row_off)
        )

        transform = src.window_transform(window)
        profile = src.profile.copy()
        profile.update(height=window.height, width=window.width, transform=transform,
                       dtype=np.uint8, count=1, nodata=None)

    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(mask, 1)

    return True


def process_raw_image_for_date(
    date_str: str,
    raw_dir: str,
    roi_bbox: Dict,
    clean_func=None,
    **clean_kwargs
):
    """
    处理指定日期的原始影像（不保存中间文件）
    参数：
        date_str: 日期
        raw_dir: 原始影像目录
        roi_bbox: ROI范围
        clean_func: 清理函数
        **clean_kwargs: 清理函数参数
    返回：
        (data, profile, error)
    """
    raw_files = get_files_by_date(raw_dir)
    if date_str not in raw_files:
        return None, None, f"日期 {date_str} 无原始文件"

    data, profile, err = load_raw_and_process(
        raw_files[date_str],
        roi_bbox,
        process_func=clean_func,
        **clean_kwargs
    )
    return data, profile, err
