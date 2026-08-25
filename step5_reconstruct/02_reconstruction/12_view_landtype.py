# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import zarr
import rasterio
from rasterio.transform import Affine
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

# =========================
# 输入输出路径
# =========================
zarr_path = r"F:\TSR_test\Dataset\Zarr\chonming.zarr"
out_tif = r"F:\TSR_test\Dataset\Zarr\chonming_2025.tif"
out_png = r"F:\TSR_test\Dataset\Zarr\chonming_2025.png"
# =========================
# 读取 Zarr
# =========================
root = zarr.open_group(zarr_path, mode="r")

var_name = "landtype_2025"
if var_name not in root:
    raise KeyError(f"Zarr 中不存在变量: {var_name}")

arr = root[var_name][:]   # shape 应为 (H, W)
if arr.ndim != 2:
    raise ValueError(f"{var_name} 应为二维，当前 shape={arr.shape}")

H, W = arr.shape
print(f"{var_name} shape = {arr.shape}")

# =========================
# 读取空间参考
# =========================
crs = root.attrs.get("crs", None)
transform_list = root.attrs.get("transform", None)

if transform_list is None:
    raise ValueError("Zarr attrs 中没有 transform，无法写出带地理参考的 tif")

transform = Affine(*transform_list)

# =========================
# 写 GeoTIFF
# =========================
profile = {
    "driver": "GTiff",
    "height": H,
    "width": W,
    "count": 1,
    "dtype": arr.dtype,
    "crs": crs,
    "transform": transform,
    "nodata": 255,   # 255 作为未分类
    "compress": "lzw",
}

with rasterio.open(out_tif, "w", **profile) as dst:
    dst.write(arr, 1)

print(f"GeoTIFF 已输出: {out_tif}")

# =========================
# 绘制 PNG 方便查看空间分布
# 0=潮间带, 1=陆地, 2=永久水体, 255=未分类
# =========================
show_arr = arr.copy()

cmap = ListedColormap([
    "#f2c94c",  # 0 潮间带
    "#7cb342",  # 1 陆地
    "#4a90e2",  # 2 永久水体
    "#bdbdbd",  # 255 未分类
])

# 分类边界
bounds = [-0.5, 0.5, 1.5, 2.5, 255.5]
norm = BoundaryNorm(bounds, cmap.N)

plt.figure(figsize=(8, 8))
im = plt.imshow(show_arr, cmap=cmap, norm=norm)
plt.title("landtype_2025")
plt.axis("off")

# 自定义图例
import matplotlib.patches as mpatches
legend_handles = [
    mpatches.Patch(color="#f2c94c", label="0 Intertidal"),
    mpatches.Patch(color="#7cb342", label="1 Land"),
    mpatches.Patch(color="#4a90e2", label="2 Permanent Water"),
    mpatches.Patch(color="#bdbdbd", label="255 Unclassified"),
]
plt.legend(handles=legend_handles, loc="lower right", frameon=True)

plt.tight_layout()
plt.savefig(out_png, dpi=200)
plt.close()

print(f"PNG 已输出: {out_png}")