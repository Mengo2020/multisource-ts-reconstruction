# -*- coding: utf-8 -*-
"""
Sentinel-2 季度中值合成 - 生成AD辅助数据

功能：
1. 读取net1输出的S10融合影像和S2_mask云掩膜
2. 按季度分组计算中值合成
3. 利用云掩膜排除云/无效像素
4. 保留所有6个波段输出

核心逻辑：
- mask=1(有效) → 参与中值计算
- mask=0(云/无效) → 设为NaN不参与中值计算
- 使用nanmedian计算中值，对异常值不敏感
- 分块处理避免内存溢出
"""
import os
import sys
import warnings
import re
import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import (
    S10_DIR,  # net1输出目录
    S2_MASK_DIR,
    AD_DIR,
    QUARTERS,
    BLOCK_SIZE, MASK_VALID
)
from utils import (
    get_file_list,
    get_raster_windows
)


def get_quarter_from_date(date_str: str) -> str:
    """从日期字符串(YYYYMMDD)获取季度"""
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


def get_year_from_date(date_str: str) -> str:
    """从日期字符串提取年份"""
    return date_str[:4]


def compute_quarter_median_blockwise(
    s10_files: dict,
    mask_files: dict,
    quarter: str,
    year: str,
    output_path: str,
    meta: dict,
    block_size: int = BLOCK_SIZE
):
    """分块计算季度中值并直接写入输出文件"""
    # 筛选该季度的文件
    quarter_files = []
    for date_str, s10_path in s10_files.items():
        q = get_quarter_from_date(date_str)
        y = get_year_from_date(date_str)
        if q == quarter and y == year:
            quarter_files.append((date_str, s10_path))

    if not quarter_files:
        raise ValueError(f"{year}{quarter} 无有效Sentinel文件")

    print(f"  {year}{quarter} 文件数: {len(quarter_files)}")

    with rasterio.open(output_path, 'w', **meta) as dst_ds:
        windows = list(get_raster_windows(dst_ds, block_size))

        for window in tqdm(windows, desc=f"{year}{quarter} 处理分块"):
            block_data_list = []

            for date_str, s10_path in quarter_files:
                # 获取对应日期的掩膜
                if date_str not in mask_files:
                    continue

                mask_path = mask_files[date_str]

                try:
                    # 读取云掩膜分块
                    with rasterio.open(mask_path) as mask_ds:
                        mask = mask_ds.read(1, window=window)
                        valid_mask = (mask == MASK_VALID).astype(bool)

                    # 读取Sentinel影像分块
                    with rasterio.open(s10_path) as src_ds:
                        data = src_ds.read(window=window, out_dtype=np.float32)
                        # 应用掩膜（无效像素设为np.nan）
                        masked_data = np.where(valid_mask[np.newaxis, :, :], data, np.nan)

                    block_data_list.append(masked_data)
                except Exception as e:
                    warnings.warn(f"读取{os.path.basename(s10_path)}分块失败：{str(e)}，跳过")
                    continue

            # 计算该分块的中值
            if block_data_list:
                stacked_block = np.stack(block_data_list, axis=0)
                median_block = np.nanmedian(stacked_block, axis=0)
                # nan替换为0
                median_block = np.nan_to_num(median_block, nan=0)
            else:
                median_block = np.zeros(
                    (meta['count'], window.height, window.width),
                    dtype=meta['dtype']
                )

            dst_ds.write(median_block, window=window)


def init_output_meta(s10_path: str) -> dict:
    """初始化输出影像的元数据（保留所有6个波段）"""
    with rasterio.open(s10_path) as src_ds:
        meta = src_ds.meta.copy()

        # 保持6个波段
        meta.update(
            count=6,
            driver='GTiff',
            dtype='float32',
            nodata=0,
            compress='DEFLATE',
            predictor=2,
            blockxsize=BLOCK_SIZE,
            blockysize=BLOCK_SIZE
        )

    return meta


def main():
    print("=" * 80)
    print("Sentinel-2 季度中值合成 - 生成AD")
    print("=" * 80)

    # 1. 获取S2_mask和S10文件字典
    print("\n===== 读取并匹配文件 =====")
    mask_files = get_file_list(S2_MASK_DIR)
    s10_files = get_file_list(S10_DIR)  # net1输出目录

    print(f"  S10文件数(net1输出): {len(s10_files)}")
    print(f"  S2_mask文件数: {len(mask_files)}")

    if not s10_files:
        print("错误: S10目录为空，请先运行net1推理")
        return

    if not mask_files:
        print("错误: S2_mask目录为空")
        return

    # 2. 匹配文件
    unmatched_masks = []
    matched_pairs = {}
    for date_str in mask_files.keys():
        mask_path = mask_files[date_str]
        if date_str in s10_files:
            matched_pairs[date_str] = (s10_files[date_str], mask_path)
        else:
            unmatched_masks.append(date_str)

    print(f"\n匹配结果：")
    print(f"  成功匹配: {len(matched_pairs)} 对")
    print(f"  未匹配掩膜: {len(unmatched_masks)} 个")

    if not matched_pairs:
        print("无匹配文件，退出程序")
        return

    # 3. 按季度分组
    print("\n===== 按季度分组文件 =====")
    matched_sentinel = {date: path for date, (path, _) in matched_pairs.items()}

    # 获取所有涉及的年份
    years = set()
    for date_str in matched_sentinel.keys():
        years.add(get_year_from_date(date_str))

    quarter_groups = {q: [] for q in QUARTERS.keys()}
    for date_str, path in matched_sentinel.items():
        quarter = get_quarter_from_date(date_str)
        if quarter:
            quarter_groups[quarter].append((date_str, path))

    for q, files in quarter_groups.items():
        print(f"  {q}: {len(files)} 个文件")

    # 4. 初始化输出元数据（保留所有6个波段）
    first_s10_path = next(iter(matched_sentinel.values()))
    output_meta = init_output_meta(first_s10_path)

    # 5. 逐季度计算中值合成
    print("\n===== 开始季度中值合成 =====")

    for year in sorted(years):
        for quarter, files in quarter_groups.items():
            if not files:
                continue

            # 检查该年份该季度是否有文件
            quarter_files_in_year = [(d, p) for d, p in files if get_year_from_date(d) == year]
            if not quarter_files_in_year:
                continue

            print(f"\n处理 {year}{quarter}...")

            output_path = os.path.join(AD_DIR, f"{year}{quarter}_median.tif")

            # 检查是否已存在
            if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
                print(f"  已存在，跳过: {os.path.basename(output_path)}")
                continue

            try:
                # 整理该季度该年份的文件
                s10_dict_for_quarter = {d: p for d, p in quarter_files_in_year}

                compute_quarter_median_blockwise(
                    s10_dict_for_quarter,
                    {d: mask_files[d] for d in mask_files if d in s10_dict_for_quarter},
                    quarter,
                    year,
                    output_path,
                    output_meta
                )
                print(f"  {year}{quarter} 合成完成: {output_path}")
            except Exception as e:
                warnings.warn(f"{year}{quarter} 处理失败: {str(e)}")
                continue

    print("\n" + "=" * 80)
    print("季度中值合成完成!")
    print(f"输出目录: {AD_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
