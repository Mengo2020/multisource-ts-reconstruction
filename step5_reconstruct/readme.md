# step5_reconstruct · 时间序列重建

本步骤读取 step4 输出的逐日时间序列（`中间处理\TS`），写入 Zarr，完成薄云移除、逐年谐波重建并导出 tif。

## 处理流程

```
01_write_data/                 02_reconstruction/
  01_create_grid.py  ──┐            03_remove_cloud.py      （薄云清洗 zarr → zarr_cleaned）
  03_build_zarr.py ────┼→ zarr ──→ 04_reconstruct_harmonic.py （逐年重建 → results/ZZZ_*.zarr）
  04_write_tide.py     │            13_export_tif.py        （结果导出 tif）
  05_write_landtype.py │            05_reconstruct_adaptive.py （可选增强）
  06_write_landsat.py  │                
  07_verify_zarr.py ───┘
```

一键运行：

```bash
python run.py                  # 写入数据 + 时间序列重建
python 01_write_data/run.py    # 只写入数据
python 02_reconstruction/run.py # 只时间序列重建（移云 → 重建 → tif）
```

> 前置：`01_write_data/get_tide_height.m` 为 MATLAB 脚本，需先运行生成 `tide_height_grid.csv`，
> 之后 `01_write_data/04_write_tide.py` 才能把潮高写入 zarr。缺失时潮间带像元无法使用潮位信息。

## 关键产物

| 阶段 | 产物 | 说明 |
|------|------|------|
| 写入 | `时间序列重建\zarr` | 多年影像总库（original/time_ns/tide_height/...） |
| 移云 | `时间序列重建\zarr_cleaned` | 薄云观测置 NODATA 后的清洗库 |
| 重建 | `时间序列重建\results\ZZZ_{年}_result.zarr` | 逐年谐波重建结果（deal/combined/original） |
| 导出 | `时间序列重建\tif\{年}\` | 逐日多波段 GeoTIFF |

各路径统一在 [config.py](config.py) 定义（数据根来自顶层 [project_config.py](../project_config.py)）。

## 方法

- 谐波 / 稳健拟合 + 传感器权重，见 `02_reconstruction/04_reconstruct_harmonic.py`
- 薄云移除依据 Sun et al. (2024)，见 `02_reconstruction/03_remove_cloud.py`
- 对抗不规则观测（`02_reconstruction/05_reconstruct_adaptive.py`）为可选增强分支
