# -*- coding: utf-8 -*-
"""
step3_fusion - 统一配置
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from project_config import PREPROCESS_DIR, FUSION_DIR  # noqa: E402

# ===================== 基础路径 =====================
# 输入：step2 预处理输出
INPUT_BASE = PREPROCESS_DIR

# 输出：step3 时空融合结果
OUTPUT_BASE = FUSION_DIR

# ===================== 输入目录 =====================
S10_INPUT_DIR = os.path.join(INPUT_BASE, "S10")     # 4波段: B08/B04/B03/B02
S20_INPUT_DIR = os.path.join(INPUT_BASE, "S20")     # 3波段: B12/B11/B8A
S2_MASK_DIR   = os.path.join(INPUT_BASE, "S2_mask")  # 云掩膜

L30_INPUT_DIR = os.path.join(INPUT_BASE, "L30")     # 6波段: B7/B6/B5/B4/B3/B2
LR_DIR = L30_INPUT_DIR                               # net2推理需要的LR数据(同L30)
L15_INPUT_DIR = os.path.join(INPUT_BASE, "L15")     # 1波段: B8
L30_MASK_DIR  = os.path.join(INPUT_BASE, "L30_mask") # 云掩膜

# ===================== 输出目录 =====================
S10_DIR = os.path.join(OUTPUT_BASE, "S10")   # net1融合 (6波段)
SR_DIR  = os.path.join(OUTPUT_BASE, "sr")    # L30重采样至10m
PAN_DIR = os.path.join(OUTPUT_BASE, "PAN")   # L15重采样至10m
AD_DIR  = os.path.join(OUTPUT_BASE, "AD")    # 季度中值合成
L10_DIR = os.path.join(OUTPUT_BASE, "L10")   # net2融合 (6波段)

# 创建输出目录
for dir_path in [S10_DIR, SR_DIR, PAN_DIR, AD_DIR, L10_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# ===================== 季度划分 =====================
QUARTERS = {
    "Q1": (1, 3),
    "Q2": (4, 6),
    "Q3": (7, 9),
    "Q4": (10, 12)
}

# ===================== 数据处理参数 =====================
BLOCK_SIZE = 1024
TARGET_RESOLUTION = 10  # 10m

# ===================== 掩膜约定 =====================
# 1 = 有效晴空，0 = 云/无效
MASK_VALID = 1
MASK_INVALID = 0