# -*- coding: utf-8 -*-
"""
Landsat影像重采样到10m分辨率

功能：
1. L15 (15m单波段全色) → 重采样到10m → 输出到PAN目录
2. L30 (30m多光谱,6波段) → 重采样到10m → 输出到SR目录
3. 使用双三次插值(bicubic)，保留地理参考信息

核心逻辑：
- 计算缩放比例: L15=15/10=1.5, L30=30/10=3
- 使用skimage.transform.resize进行双三次插值
- 更新地理变换，分辨率从原分辨率改为10m
- 保持左上角坐标不变
"""
import os
import sys
import warnings
import numpy as np
import rasterio
from rasterio.enums import Resampling
from tqdm import tqdm
from skimage.transform import resize

sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import (
    L15_INPUT_DIR,
    L30_INPUT_DIR,
    PAN_DIR,
    SR_DIR,
    TARGET_RESOLUTION
)


def get_date_from_filename(filename: str) -> str:
    """从文件名提取YYYYMMDD日期"""
    import re
    match = re.search(r"(\d{8})", filename)
    return match.group(1) if match else ""


def resample_image(
    input_path: str,
    output_path: str,
    target_resolution: float,
    resampling_order: int = 3
) -> bool:
    """
    重采样单景影像到目标分辨率

    参数:
        input_path: 输入影像路径
        output_path: 输出影像路径
        target_resolution: 目标分辨率(m)
        resampling_order: 插值阶数，3=双三次
    返回:
        是否成功
    """
    try:
        with rasterio.open(input_path) as src_ds:
            # 获取原始分辨率
            src_transform = src_ds.transform
            src_resolution = src_transform[0]  # 像元大小(Affine)
            src_band_count = src_ds.count
            src_meta = src_ds.meta.copy()

            # 计算缩放比例
            scale_factor = src_resolution / target_resolution
            print(f"    源分辨率: {src_resolution}m, 目标分辨率: {target_resolution}m")
            print(f"    缩放比例: {scale_factor:.4f}")
            print(f"    波段数: {src_band_count}")

            # 计算新尺寸
            new_width = int(src_ds.width * scale_factor)
            new_height = int(src_ds.height * scale_factor)
            print(f"    原尺寸: {src_ds.width}×{src_ds.height}")
            print(f"    新尺寸: {new_width}×{new_height}")

            # 构建新的地理变换
            # Affine(a, b, c, d, e, f) = (像元宽, 旋转, x_min, 旋转, 像元高, y_max)
            new_transform = rasterio.Affine(
                target_resolution,      # a: 像元宽
                src_transform[1],      # b: 旋转(通常=0)
                src_transform[2],      # c: x_min(左上角x)
                src_transform[3],      # d: 旋转(通常=0)
                -target_resolution,    # e: 像元高(负值)
                src_transform[5],      # f: y_max(左上角y)
                src_transform[6],
                src_transform[7],
                src_transform[8]
            )

            # 更新元数据
            new_meta = src_meta.copy()
            new_meta.update({
                'width': new_width,
                'height': new_height,
                'transform': new_transform,
                'dtype': 'float32',
                'compress': 'DEFLATE',
                'predictor': 2
            })

            # 读取并重采样每个波段
            print(f"    正在重采样...")
            resized_data = np.zeros(
                (src_band_count, new_height, new_width),
                dtype=np.float32
            )

            for band_idx in range(src_band_count):
                # 读取当前波段
                band_data = src_ds.read(band_idx + 1, out_dtype=np.float32)

                # 双三次插值重采样
                resized_band = resize(
                    band_data,
                    (new_height, new_width),
                    order=resampling_order,      # 3=双三次
                    mode='edge',                  # 边缘处理
                    preserve_range=True,          # 保持原始值范围
                    anti_aliasing=True            # 抗锯齿
                )

                resized_data[band_idx] = resized_band.astype(np.float32)
                print(f"    波段 {band_idx + 1}/{src_band_count} 完成")

            # 写入输出文件
            with rasterio.open(output_path, 'w', **new_meta) as dst_ds:
                dst_ds.write(resized_data)

            print(f"    保存成功: {os.path.basename(output_path)}")
            return True

    except Exception as e:
        print(f"    重采样失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def process_l15():
    """处理L15影像: 15m单波段 → 10m"""
    print("\n" + "=" * 80)
    print("Step 1: L15 重采样 (15m → 10m)")
    print("=" * 80)

    # 创建输出目录
    os.makedirs(PAN_DIR, exist_ok=True)
    print(f"输入目录: {L15_INPUT_DIR}")
    print(f"输出目录: {PAN_DIR}")

    # 获取所有L15文件
    if not os.path.exists(L15_INPUT_DIR):
        print(f"错误: L15目录不存在: {L15_INPUT_DIR}")
        return 0

    tif_files = [f for f in os.listdir(L15_INPUT_DIR) if f.endswith('.tif')]
    print(f"找到 {len(tif_files)} 个L15影像")

    if not tif_files:
        print("没有找到L15影像文件")
        return 0

    success_count = 0
    fail_count = 0

    for tif_file in tqdm(tif_files, desc="L15重采样"):
        input_path = os.path.join(L15_INPUT_DIR, tif_file)
        output_path = os.path.join(PAN_DIR, tif_file)  # 保持原文件名

        # 跳过已存在的文件
        if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
            print(f"\n    已存在，跳过: {tif_file}")
            success_count += 1
            continue

        print(f"\n处理: {tif_file}")
        date_str = get_date_from_filename(tif_file)
        if not date_str:
            print(f"    无法提取日期，跳过")
            fail_count += 1
            continue

        # L15是单波段，分辨率15m
        # 目标分辨率10m，缩放比例 = 15/10 = 1.5
        if resample_image(input_path, output_path, TARGET_RESOLUTION, resampling_order=3):
            success_count += 1
        else:
            fail_count += 1

    print("\n" + "-" * 40)
    print(f"L15重采样完成: 成功={success_count}, 失败={fail_count}")
    return success_count


def process_l30():
    """处理L30影像: 30m多光谱(6波段) → 10m"""
    print("\n" + "=" * 80)
    print("Step 2: L30 重采样 (30m → 10m)")
    print("=" * 80)

    # 创建输出目录
    os.makedirs(SR_DIR, exist_ok=True)
    print(f"输入目录: {L30_INPUT_DIR}")
    print(f"输出目录: {SR_DIR}")

    # 获取所有L30文件
    if not os.path.exists(L30_INPUT_DIR):
        print(f"错误: L30目录不存在: {L30_INPUT_DIR}")
        return 0

    tif_files = [f for f in os.listdir(L30_INPUT_DIR) if f.endswith('.tif')]
    print(f"找到 {len(tif_files)} 个L30影像")

    if not tif_files:
        print("没有找到L30影像文件")
        return 0

    success_count = 0
    fail_count = 0

    for tif_file in tqdm(tif_files, desc="L30重采样"):
        input_path = os.path.join(L30_INPUT_DIR, tif_file)
        output_path = os.path.join(SR_DIR, tif_file)  # 保持原文件名

        # 跳过已存在的文件
        if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
            print(f"\n    已存在，跳过: {tif_file}")
            success_count += 1
            continue

        print(f"\n处理: {tif_file}")
        date_str = get_date_from_filename(tif_file)
        if not date_str:
            print(f"    无法提取日期，跳过")
            fail_count += 1
            continue

        # L30是30m，检查波段数
        with rasterio.open(input_path) as src_ds:
            band_count = src_ds.count
            print(f"    检测到波段数: {band_count}")

        # L30是6波段，分辨率30m
        # 目标分辨率10m，缩放比例 = 30/10 = 3
        if resample_image(input_path, output_path, TARGET_RESOLUTION, resampling_order=3):
            success_count += 1
        else:
            fail_count += 1

    print("\n" + "-" * 40)
    print(f"L30重采样完成: 成功={success_count}, 失败={fail_count}")
    return success_count


def main():
    print("=" * 80)
    print("Landsat影像重采样到10m")
    print("=" * 80)
    print(f"目标分辨率: {TARGET_RESOLUTION}m")
    print(f"L15缩放比例: 15/{TARGET_RESOLUTION} = {15/TARGET_RESOLUTION}")
    print(f"L30缩放比例: 30/{TARGET_RESOLUTION} = {30/TARGET_RESOLUTION}")
    print(f"插值方法: 双三次插值 (bicubic, order=3)")

    # Step 1: L15重采样
    l15_success = process_l15()

    # Step 2: L30重采样
    l30_success = process_l30()

    # 总结
    print("\n" + "=" * 80)
    print("重采样完成!")
    print("=" * 80)
    print(f"L15 → PAN: {l15_success} 景")
    print(f"L30 → SR:  {l30_success} 景")
    print(f"\n输出目录:")
    print(f"  PAN: {PAN_DIR}")
    print(f"  SR:  {SR_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
