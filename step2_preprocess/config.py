# -*- coding: utf-8 -*-
"""
step2_preprocess - 统一配置
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from project_config import RAW_DIR, PREPROCESS_DIR, TARGET_EPSG  # noqa: E402

# ============================= 基础路径配置 =============================
# 输入路径（step1 下载的输出）
BASE_INPUT = RAW_DIR
# 输出路径
BASE_OUTPUT = PREPROCESS_DIR

S10_INPUT = os.path.join(BASE_INPUT, "S10")
S20_INPUT = os.path.join(BASE_INPUT, "S20")
S2_MASK_INPUT = os.path.join(BASE_INPUT, "S2_mask")
L15_INPUT = os.path.join(BASE_INPUT, "L15")
L30_INPUT = os.path.join(BASE_INPUT, "L30")
L30_MASK_INPUT = os.path.join(BASE_INPUT, "L30_mask")

S10_OUTPUT = os.path.join(BASE_OUTPUT, "S10")
S20_OUTPUT = os.path.join(BASE_OUTPUT, "S20")
S2_MASK_OUTPUT = os.path.join(BASE_OUTPUT, "S2_mask")
L15_OUTPUT = os.path.join(BASE_OUTPUT, "L15")
L30_OUTPUT = os.path.join(BASE_OUTPUT, "L30")
L30_MASK_OUTPUT = os.path.join(BASE_OUTPUT, "L30_mask")

# 创建输出目录
for dir_path in [S10_OUTPUT, S20_OUTPUT, S2_MASK_OUTPUT,
                 L15_OUTPUT, L30_OUTPUT, L30_MASK_OUTPUT]:
    os.makedirs(dir_path, exist_ok=True)

# ============================= 区域配置 =============================
# 目标 ROI (UTM 坐标, EPSG:32651)
# [minx, miny, maxx, maxy]
# 建议先运行 00_calculate_roi.py 自动计算所有影像的交集
ROI_BBOX_UTM = {
    "left": 402000.0,
    "bottom": 3446040.0,
    "right": 411960.0,
    "top": 3456000.0
}
# TARGET_EPSG 已从 project_config 导入

# ============================= 数据处理参数 =============================
# 反射率范围
MIN_REFLECTANCE = 0.0
MAX_REFLECTANCE = 1.0

# 云掩膜扩张像素数（可选）
MASK_DILATION_PIXELS = 2

# 波段配置
# Sentinel-2 10m: B02(B), B03(G), B04(R), B08(NIR)
S10_BANDS = ["B02", "B03", "B04", "B08"]
# Sentinel-2 20m: B8A(NIR), B11(SWIR1), B12(SWIR2)
S20_BANDS = ["B8A", "B11", "B12"]
# Landsat 8: B2(B), B3(G), B4(R), B5(NIR), B6(SWIR1), B7(SWIR2)
L30_BANDS = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]

# Sentinel-2 偏移修正（已在01数据下载阶段处理，这里不需要重复处理）
# S2_OFFSET_DATE = "20220125"
# S2_OFFSET_VALUE = 0.1

# ============================= 云掩膜约定 =============================
# 0 = 无效/云
# 1 = 有效
MASK_VALID = 1
MASK_INVALID = 0
