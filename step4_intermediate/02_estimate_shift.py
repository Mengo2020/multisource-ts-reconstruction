# -*- coding: utf-8 -*-
"""
数据中间处理 - 1. 地理配准（Landsat → Sentinel基准面）

流程：
1. 取第一年数据，各生成一张年度无云中值合成影像（Sentinel + Landsat）
2. 以B04波段为参考，计算两者之间的偏移量
3. 将偏移量应用于所有Landsat影像

依赖：
    pip install arosics numpy rasterio tqdm
"""
import os
import sys
import re
import warnings
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling
from tqdm import tqdm

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    S10_DIR, L10_DIR,
    S2_MASK_DIR, L30_MASK_DIR, L30_MASK_10M_DIR,
    REGISTERED_L10_DIR,
    SENTINEL_REF_BAND, LANDSAT_REF_BAND,
    NODATA
)


def get_files_by_date(directory):
    """获取目录下所有tif文件，按日期索引"""
    files = {}
    if not os.path.exists(directory):
        return files
    for fname in os.listdir(directory):
        if fname.endswith('.tif'):
            m = re.search(r'(\d{8})', fname)
            if m:
                files[m.group(1)] = os.path.join(directory, fname)
    return files


def get_raster_windows(src_ds, block_size=1024):
    """生成栅格分块窗口"""
    for y in range(0, src_ds.height, block_size):
        for x in range(0, src_ds.width, block_size):
            h = min(block_size, src_ds.height - y)
            w = min(block_size, src_ds.width - x)
            yield Window(x, y, w, h)


def compute_annual_median(image_files, mask_files, output_path, block_size=1024):
    """
    计算年度无云中值合成影像
    mask=1(有效) 参与计算，mask=0(云) 设为NaN不参与
    image_files: [(date_str, path), ...] 同一年所有影像
    """
    if not image_files:
        return False

    # 读取第一张影像获取元数据
    with rasterio.open(image_files[0][1]) as src:
        meta = src.meta.copy()
        meta.update(
            dtype='float32',
            nodata=NODATA,
            compress='deflate',
            blockxsize=block_size,
            blockysize=block_size
        )

    with rasterio.open(output_path, 'w', **meta) as dst:
        windows = list(get_raster_windows(dst, block_size))

        for window in tqdm(windows, desc="  分块处理"):
            block_list = []

            for date_str, img_path in image_files:
                if date_str not in mask_files:
                    continue
                mask_path = mask_files[date_str]

                try:
                    with rasterio.open(mask_path) as mask_ds:
                        mask = mask_ds.read(1, window=window)
                        valid = (mask == 1).astype(bool)

                    with rasterio.open(img_path) as src_ds:
                        data = src_ds.read(window=window, out_dtype=np.float32)
                        masked = np.where(valid[np.newaxis, :, :], data, np.nan)

                    block_list.append(masked)
                except Exception:
                    continue

            if block_list:
                stacked = np.stack(block_list, axis=0)
                median = np.nanmedian(stacked, axis=0)
                median = np.nan_to_num(median, nan=NODATA)
            else:
                median = np.zeros((meta['count'], window.height, window.width), dtype=np.float32)

            dst.write(median, window=window)

    return True


def calculate_offset(ref_path, tgt_path, band_ref=4, band_tgt=4):
    """
    使用arosics计算Sentinel和Landsat之间的偏移量
    """
    try:
        from arosics import COREG

        coreg = COREG(
            ref_path,         # Sentinel参考
            tgt_path,         # Landsat待校正
            r_b4match=band_ref,
            s_b4match=band_tgt,
            match_gsd=False,
            ws=(512, 512),
            max_shift=20,
            fmt_out='GTiff'
        )

        coreg.calculate_spatial_shifts()
        info = coreg.coreg_info

        if info.get('success', False):
            shift_px = info['corrected_shifts_px']
            shift_x = shift_px.get('x', 0.0)
            shift_y = shift_px.get('y', 0.0)
            reliability = info.get('reliability', info.get('est_reliability', 0))
            print(f"  偏移量: ΔX={shift_x:.3f}px, ΔY={shift_y:.3f}px, 可靠性={reliability:.1f}%")
            return shift_x, shift_y, True
        else:
            print("  [WARN] 配准失败")
            return 0, 0, False

    except ImportError:
        print("  [WARN] arosics未安装，跳过配准，偏移量设为0")
        return 0, 0, False
    except Exception as e:
        print(f"  [WARN] 配准出错: {e}")
        return 0, 0, False


def apply_shift_to_image(input_path, output_path, shift_x, shift_y, ref_path=None):
    """
    将偏移量应用到单张Landsat影像，重采样到Sentinel参考网格
    1. 先对Landsat数据做像素级平移（scipy.ndimage.shift，支持亚像素）
    2. 再重采样到 Sentinel 参考影像的网格
    3. 黑边用原始Landsat数据填充
    """
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
        return True

    if ref_path is None or not os.path.exists(ref_path):
        print(f"  [WARN] 无参考影像，仅平移")
        with rasterio.open(input_path) as src:
            transform = src.transform
            new_transform = rasterio.Affine(
                transform.a, transform.b, transform.c + shift_x * transform.a,
                transform.d, transform.e, transform.f + shift_y * transform.e
            )
            profile = src.profile.copy()
            profile.update(transform=new_transform, compress='deflate')
            data = src.read()
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(data)
        return True

    try:
        from scipy.ndimage import shift as ndshift

        # 1. 读取Sentinel参考网格
        with rasterio.open(ref_path) as ref:
            ref_transform = ref.transform
            ref_crs = ref.crs
            ref_width = ref.width
            ref_height = ref.height

        # 2. 读取Landsat影像，先做像素级平移
        with rasterio.open(input_path) as src:
            band_count = src.count
            src_transform = src.transform
            src_crs = src.crs
            src_nodata = src.nodata if src.nodata is not None else 0

            data = src.read().astype(np.float32)

            # 像素级平移（亚像素精度，双三次插值）
            # shift_x>0 表示向右移，shift_y>0 表示向下移
            shifted_data = np.zeros_like(data)
            for band in range(band_count):
                shifted_data[band] = ndshift(
                    data[band],
                    shift=(shift_y, shift_x),  # (row, col)
                    order=3,                    # 双三次插值
                    mode='constant',
                    cval=0.0
                )

            # 3. 将平移后的Landsat重采样到Sentinel网格
            # 注意：src_transform用原始变换，因为数据已经物理平移了
            shifted = np.zeros((band_count, ref_height, ref_width), dtype=np.float32)
            for band in range(1, band_count + 1):
                reproject(
                    source=shifted_data[band - 1],
                    destination=shifted[band - 1],
                    src_transform=src_transform,  # 原始变换（数据已平移）
                    src_crs=src_crs,
                    dst_transform=ref_transform,
                    dst_crs=ref_crs,
                    resampling=Resampling.cubic,
                    src_nodata=0,
                    dst_nodata=0
                )

            # 4. 原始Landsat重采样到Sentinel网格（不平移，用于填充黑边）
            original = np.zeros((band_count, ref_height, ref_width), dtype=np.float32)
            for band in range(1, band_count + 1):
                reproject(
                    source=data[band - 1],
                    destination=original[band - 1],
                    src_transform=src_transform,
                    src_crs=src_crs,
                    dst_transform=ref_transform,
                    dst_crs=ref_crs,
                    resampling=Resampling.cubic,
                    src_nodata=src_nodata,
                    dst_nodata=0
                )

        # 5. 填充黑边
        black_mask = (shifted == 0)
        shifted[black_mask] = original[black_mask]

        # 6. 保存
        profile = {
            'driver': 'GTiff',
            'height': ref_height,
            'width': ref_width,
            'count': band_count,
            'dtype': 'float32',
            'crs': ref_crs,
            'transform': ref_transform,
            'nodata': 0,
            'compress': 'deflate',
            'zlevel': 6
        }
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(shifted)

        return True

    except Exception as e:
        print(f"  [FAIL] {os.path.basename(input_path)}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("=" * 80)
    print("地理配准：Landsat → Sentinel基准面")
    print("=" * 80)

    # 读取所有影像
    s10_images = get_files_by_date(S10_DIR)
    l10_images = get_files_by_date(L10_DIR)
    s2_mask = get_files_by_date(S2_MASK_DIR)
    l30_mask = get_files_by_date(L30_MASK_10M_DIR)

    if not s10_images or not l10_images:
        print("[ERROR] S10或L10目录为空")
        return

    # 取第一年
    first_year = min(set(s10_images.keys()) | set(l10_images.keys()))[:4]
    print(f"\n基准年份: {first_year}")

    s10_year = [(d, p) for d, p in s10_images.items() if d.startswith(first_year)]
    l10_year = [(d, p) for d, p in l10_images.items() if d.startswith(first_year)]

    print(f"  Sentinel: {len(s10_year)} 景")
    print(f"  Landsat:  {len(l10_year)} 景")

    # 合成目录
    temp_dir = os.path.dirname(REGISTERED_L10_DIR)
    sentinel_ref = os.path.join(temp_dir, f"S2_{first_year}_median.tif")
    landsat_ref = os.path.join(temp_dir, f"L10_{first_year}_median.tif")

    # 1. 生成Sentinel年度中值合成
    print(f"\n[1/4] 生成Sentinel {first_year}年度中值合成...")
    if not os.path.exists(sentinel_ref) or os.path.getsize(sentinel_ref) <= 1024:
        compute_annual_median(s10_year, s2_mask, sentinel_ref)
    else:
        print(f"  已存在，跳过")

    # 2. 生成Landsat年度中值合成
    print(f"\n[2/4] 生成Landsat {first_year}年度中值合成...")
    if not os.path.exists(landsat_ref) or os.path.getsize(landsat_ref) <= 1024:
        compute_annual_median(l10_year, l30_mask, landsat_ref)
    else:
        print(f"  已存在，跳过")

    # 3. 计算偏移量
    print(f"\n[3/4] 计算偏移量...")
    sx, sy, ok = calculate_offset(sentinel_ref, landsat_ref, SENTINEL_REF_BAND, LANDSAT_REF_BAND)
    if not ok:
        print("  偏移量计算失败，使用默认值0")
        sx, sy = 0, 0
    print(f"  最终偏移量: ΔX={sx:.3f}px, ΔY={sy:.3f}px")

    # 4. 应用到所有Landsat影像（重采样到Sentinel参考网格）
    print(f"\n[4/4] 应用偏移量到所有Landsat影像（共{len(l10_images)}景）...")
    success = 0
    for date_str, img_path in tqdm(sorted(l10_images.items()), desc="  配准Landsat"):
        out_path = os.path.join(REGISTERED_L10_DIR, f"{date_str}.tif")
        if apply_shift_to_image(img_path, out_path, sx, sy, sentinel_ref):
            success += 1

    print(f"\n{'=' * 80}")
    print(f"配准完成！共处理 {success}/{len(l10_images)} 景Landsat影像")
    print(f"配准后影像: {REGISTERED_L10_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()