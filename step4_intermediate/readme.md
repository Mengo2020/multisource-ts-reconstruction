# step4_intermediate · 中间处理

读取 step3 时空融合结果（`时空融合\S10`、`时空融合\L10`）与 step2 云掩膜，完成 **Landsat 配准到 Sentinel 基准面 → 去云 → 逐日合并**，产出连续逐日时间序列（`中间处理\TS\*.tif`），供 step5 重建使用。

一键运行：

```bash
python run.py    # 依次：01 掩膜重采样 → 02 配准 → 03 去云 → 04 合并
```

## 输入

### 光学影像（已时空融合，10m分辨率）

| 类型 | 目录 | 波段 |
|------|------|------|
| Landsat 8/9 | `时空融合\L10\` | B7, B6, B5, B4, B3, B2 (共6个) |
| Sentinel-2 | `时空融合\S10\` | B12, B11, B8A, B04, B03, B02 (共6个) |

### 云掩膜（1=有效像素）

| 类型 | 目录 |
|------|------|
| L_mask | `预处理影像\L30_mask\` |
| S_mask | `预处理影像\S2_mask\` |

## 操作流程

### 1. 地理配准（Landsat → Sentinel基准面）

以B04波段为参考，将Landsat影像校正到Sentinel的基准面。

**问题**：部分日期Landsat和Sentinel不同时存在，无法直接计算偏移量。

**方案**：分别生成Landsat和Sentinel的**无云中值合成影像**作为基准参考，计算两者之间的偏移量，将该偏移量应用于所有Landsat影像。

### 2. 云掩膜去云处理

利用mask影像去除云影像素，将无效像素设为NODATA。

### 3. 同一日影像匹配

按日期匹配Landsat和Sentinel影像，**优先选取Sentinel**（即同一日期有Sentinel则用Sentinel，无Sentinel时才用Landsat）。

### 4. 合成时间序列影像

将处理后的Landsat和Sentinel影像合并到同一文件夹，组成连续时间序列影像。

## 相关路径

```python
# 输入（来自顶层 project_config.py，经本步 config.py 导入）
TIF_BASE  = FUSION_DIR       # 时空融合 S10/, L10/
MASK_BASE = PREPROCESS_DIR   # 预处理影像 S2_mask/, L30_mask/

# 输出
OUTPUT_BASE = INTERMEDIATE_DIR  # 中间处理 TS/ (最终时间序列)
```

## 脚本对应

| 序号 | 脚本 | 功能 | 输入 | 输出 |
|------|------|------|------|------|
| 1 | `01_resample_lmask.py` | L30_mask 重采样 30m→10m | L30_mask | `L30_mask_10m/` |
| 2 | `02_estimate_shift.py` | 配准 Landsat 到 Sentinel 基准面 | S10+L10+S2_mask+L30_mask_10m | `_L10_registered/` |
| 3 | `03_remove_cloud.py` | 云掩膜去云 | S10+L10+masks | `_cloud_free/` |
| 4 | `04_merge_same_day.py` | 匹配合并，优先 Sentinel | `_cloud_free/` | `TS/` |