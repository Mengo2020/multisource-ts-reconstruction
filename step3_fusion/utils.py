# -*- coding: utf-8 -*-
"""
03时空融合 - 工具函数
"""
import os
import re
import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds
from rasterio.enums import Resampling
from typing import Dict, List, Tuple, Iterator
from tqdm import tqdm
import datetime
import warnings

# ===================== 工具函数 =====================
def extract_date_from_filename(filename: str) -> str:
    """从文件名中提取YYYYMMDD格式的日期字符串"""
    date_pattern = re.compile(r"(\d{8})")
    match = date_pattern.search(filename)
    if match:
        return match.group(1)
    return ""


def get_file_list(dir_path: str, ext: str = ".tif") -> Dict[str, str]:
    """遍历目录获取文件字典（日期为键，文件路径为值）"""
    file_dict = {}
    if not os.path.exists(dir_path):
        warnings.warn(f"目录不存在：{dir_path}")
        return file_dict

    from pathlib import Path
    for file_path in Path(dir_path).rglob(f"*{ext}"):
        filename = file_path.name
        date_str = extract_date_from_filename(filename)
        if date_str:
            try:
                datetime.datetime.strptime(date_str, "%Y%m%d")
                file_dict[date_str] = str(file_path)
            except ValueError:
                warnings.warn(f"文件{filename}的日期格式无效，跳过")
    return file_dict


def get_quarter_from_date(date_str: str) -> str:
    """从日期字符串（YYYYMMDD）获取季度"""
    month = int(date_str[4:6])
    if 1 <= month <= 3:
        return "Q1"
    elif 4 <= month <= 6:
        return "Q2"
    elif 7 <= month <= 9:
        return "Q3"
    elif 10 <= month <= 12:
        return "Q4"
    return ""


def group_files_by_quarter(file_dict: Dict[str, str], quarters: Dict) -> Dict[str, List[str]]:
    """将文件按季度分组"""
    quarter_files = {q: [] for q in quarters.keys()}

    for date_str, file_path in file_dict.items():
        quarter = get_quarter_from_date(date_str)
        if quarter and quarter in quarters:
            quarter_files[quarter].append(file_path)

    return quarter_files


def get_raster_windows(src_ds: rasterio.DatasetReader, block_size: int = 1024) -> Iterator[Window]:
    """生成栅格分块窗口（避免一次性加载整幅影像）"""
    height = src_ds.height
    width = src_ds.width

    for y in range(0, height, block_size):
        for x in range(0, width, block_size):
            win_height = min(block_size, height - y)
            win_width = min(block_size, width - x)
            yield Window(x, y, win_width, win_height)


def get_quarter_for_date(date_str: str, quarters: Dict) -> str:
    """获取日期对应的季度（用于net2数据准备时查找参考）"""
    return get_quarter_from_date(date_str)


def resample_to_target_resolution(
    input_path: str,
    output_path: str,
    target_resolution: int = 10,
    resampling: Resampling = Resampling.bilinear
):
    """重采样到目标分辨率"""
    with rasterio.open(input_path) as src_ds:
        src_transform = src_ds.transform

        # 计算目标transform和尺寸
        pixel_scale = target_resolution / src_transform[0]
        new_width = int(src_ds.width / pixel_scale)
        new_height = int(src_ds.height / pixel_scale)

        new_transform = rasterio.transform.from_origin(
            src_transform[2], src_transform[5],
            target_resolution, target_resolution
        )

        # 读取并重采样
        data = src_ds.read(
            out_shape=(src_ds.count, new_height, new_width),
            resampling=resampling
        )

        # 更新元数据
        new_meta = src_ds.meta.copy()
        new_meta.update({
            'transform': new_transform,
            'width': new_width,
            'height': new_height,
            'driver': 'GTiff',
            'compress': 'DEFLATE',
            'predictor': 2
        })

        # 保存
        with rasterio.open(output_path, 'w', **new_meta) as dst_ds:
            dst_ds.write(data)
