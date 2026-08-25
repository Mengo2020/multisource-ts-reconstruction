# -*- coding: utf-8 -*-
import zarr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==================== 配置参数 ====================
BASE_DIR = r"F:\TSR_test\Dataset\Results\jiuduansha02_cleaned"
YEARS = [2019]          # 要绘制的年份列表
ROW, COL = 950, 390        # 像元位置
BAND_NAME = 'b'               # 可选 swir2, swir1, nir, r, g, b
PLOT_ORIGINAL = True          # 是否绘制原始观测点
PLOT_DEAL = True              # 是否绘制 deal 拟合线
NORMALIZE_YEAR = False        # True: 将日期统一到 2000 年，便于年际对比

ANNOTATE_POINTS = True        # 是否在图上标注原始点日期
ANNOTATE_EVERY_N = 1          # 每隔几个点标注一次；1=全部标注，2=隔一个标一个
ANNOTATE_FONT_SIZE = 8        # 标注字体大小
ANNOTATE_ROTATION = 45        # 标注旋转角度
ANNOTATE_Y_OFFSET = 0.0015    # 标注相对点的纵向偏移
PRINT_VALID_POINTS = True     # 是否在控制台打印每个有效点的日期和数值
# =================================================

plt.figure(figsize=(14, 6))

for year in YEARS:
    zarr_path = f"{BASE_DIR}\\ZZZ_{year}_result.zarr"
    try:
        root = zarr.open_group(zarr_path, mode='r')
    except Exception as e:
        print(f"警告：无法打开 {zarr_path}，跳过。错误信息：{e}")
        continue

    # 读取时间轴
    time_ns = root['time_ns'][:]
    dates = pd.to_datetime(time_ns, unit='ns')

    # 波段索引映射
    band_names = root.attrs.get('band_names', ['swir2', 'swir1', 'nir', 'r', 'g', 'b'])
    try:
        band_idx = band_names.index(BAND_NAME)
    except ValueError:
        print(f"波段 '{BAND_NAME}' 不存在于 {year} 数据集中，跳过。")
        continue

    # 提取序列
    original = root['original'][:, band_idx, ROW, COL].astype(np.float64)
    deal = root['deal'][:, band_idx, ROW, COL].astype(np.float64)
    nodata = root.attrs.get('nodata', -9999.0)

    # 无效值处理
    original = np.where(original == nodata, np.nan, original)
    deal = np.where(deal == nodata, np.nan, deal)

    # 若需要将不同年份对齐到同一参考年（便于对比季节性）
    if NORMALIZE_YEAR:
        dates_plot = dates.map(lambda dt: dt.replace(year=2000))
    else:
        dates_plot = dates

    # 绘图
    label_orig = f'{year} original' if PLOT_ORIGINAL else None
    label_deal = f'{year} deal' if PLOT_DEAL else None

    if PLOT_ORIGINAL:
        plt.plot(
            dates_plot,
            original,
            'o',
            label=label_orig,
            markersize=4,
            alpha=0.8
        )

    if PLOT_DEAL:
        plt.plot(
            dates_plot,
            deal,
            '-',
            label=label_deal,
            linewidth=1.4
        )

    # 标注原始点日期
    valid_idx = np.where(np.isfinite(original))[0]

    if ANNOTATE_POINTS and PLOT_ORIGINAL:
        for k, idx in enumerate(valid_idx):
            if k % ANNOTATE_EVERY_N != 0:
                continue

            x = dates_plot[idx]
            y = original[idx]

            # 图上显示原始日期，避免 NORMALIZE_YEAR 时丢失真实年份
            date_str = dates[idx].strftime('%Y-%m-%d')

            plt.annotate(
                date_str,
                xy=(x, y),
                xytext=(0, 6),
                textcoords='offset points',
                fontsize=ANNOTATE_FONT_SIZE,
                rotation=ANNOTATE_ROTATION,
                alpha=0.75
            )

    # 控制台打印有效点日期和值
    if PRINT_VALID_POINTS:
        print(f"\n{year} - 有效原始点明细（Band={BAND_NAME}, Pixel=({ROW},{COL})）:")
        for idx in valid_idx:
            print(f"  {dates[idx].strftime('%Y-%m-%d')}    original={original[idx]:.4f}")

    # 打印该年份统计信息
    valid_orig = np.isfinite(original).sum()
    valid_deal = np.isfinite(deal).sum()

    print(f"\n{year}:")
    print(f"  原始有效观测数 = {valid_orig}/{len(original)}, "
          f"均值 = {np.nanmean(original):.4f}, 标准差 = {np.nanstd(original):.4f}")
    print(f"  deal有效数 = {valid_deal}/{len(deal)}, "
          f"均值 = {np.nanmean(deal):.4f}, 标准差 = {np.nanstd(deal):.4f}")
    print("-" * 60)

# 图表修饰
plt.xlabel('Date' if not NORMALIZE_YEAR else 'Month-Day (year normalized)')
plt.ylabel('Reflectance')
plt.title(f'Time series at pixel ({ROW}, {COL}) - Band: {BAND_NAME}')
plt.legend(loc='best')
plt.grid(True, linestyle='--', alpha=0.6)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()