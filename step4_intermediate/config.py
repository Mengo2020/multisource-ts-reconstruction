# -*- coding: utf-8 -*-
"""
step4_intermediate - 统一配置
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from project_config import FUSION_DIR, PREPROCESS_DIR, INTERMEDIATE_DIR  # noqa: E402

# ===================== 基础路径 =====================
# 时空融合输出（输入）
TIF_BASE = FUSION_DIR
S10_DIR = os.path.join(TIF_BASE, "S10")   # Sentinel-2 融合结果
L10_DIR = os.path.join(TIF_BASE, "L10")   # Landsat 融合结果

# 云掩膜（输入）
MASK_BASE = PREPROCESS_DIR
S2_MASK_DIR = os.path.join(MASK_BASE, "S2_mask")     # Sentinel-2 云掩膜
L30_MASK_DIR = os.path.join(MASK_BASE, "L30_mask")   # Landsat 云掩膜（30m）

# 输出
OUTPUT_BASE = INTERMEDIATE_DIR
REGISTERED_L10_DIR = os.path.join(OUTPUT_BASE, "_L10_registered")  # 配准后的Landsat
CLOUD_FREE_DIR = os.path.join(OUTPUT_BASE, "_cloud_free")          # 去云后的影像
FINAL_DIR = os.path.join(OUTPUT_BASE, "TS")                        # 最终时间序列

# 重采样后的Landsat云掩膜（10m）
L30_MASK_10M_DIR = os.path.join(OUTPUT_BASE, "L30_mask_10m")

# 创建输出目录
for d in [REGISTERED_L10_DIR, CLOUD_FREE_DIR, FINAL_DIR]:
    os.makedirs(d, exist_ok=True)

# ===================== 配准参数 =====================
# 参考波段（红波段，1-based）
SENTINEL_REF_BAND = 4   # Sentinel-2 B04
LANDSAT_REF_BAND = 4    # Landsat 8 B04

# 季度划分
QUARTERS = {
    "Q1": (1, 3),
    "Q2": (4, 6),
    "Q3": (7, 9),
    "Q4": (10, 12)
}

# 无效值
NODATA = -9999