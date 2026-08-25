# -*- coding: utf-8 -*-
"""
step5_reconstruct - 统一配置
从顶层 project_config 读取共享路径；ROI 从 step2 相对路径读取。
"""

import os
import sys
import importlib.util
from pathlib import Path

# ==================== 顶层总配置 ====================
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from project_config import RECONSTRUCT_DIR, TARGET_EPSG, INTERMEDIATE_DIR  # noqa: E402

# ==================== 从 step2 读取 ROI（相对路径，随重命名/迁移自动生效） ====================
_config02_path = str(Path(__file__).resolve().parent.parent / "step2_preprocess" / "config.py")
_spec = importlib.util.spec_from_file_location("config02", _config02_path)
config02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(config02)

ROI_BBOX_UTM = config02.ROI_BBOX_UTM

# ==================== 本模块配置 ====================
# 输出目录
BASE_OUTPUT_DIR = RECONSTRUCT_DIR
os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

# 潮高 CSV（由 01_write_data/get_tide_height.m 生成，04_write_tide.py 读取）
TIDE_HEIGHT_CSV = os.path.join(Path(__file__).resolve().parent, "01_write_data", "tide_height_grid.csv")

# 本步骤内部目录链（各脚本从 config 统一取，不再内联硬编码）
TS_INPUT_DIR      = os.path.join(INTERMEDIATE_DIR, "TS")           # 输入：step4 逐日时间序列
ZARR_PATH         = os.path.join(BASE_OUTPUT_DIR, "zarr")          # 03_build_zarr：总库
ZARR_CLEANED_PATH = os.path.join(BASE_OUTPUT_DIR, "zarr_cleaned")  # 03_remove_cloud：清洗后
RESULTS_DIR       = os.path.join(BASE_OUTPUT_DIR, "results")       # 04_reconstruct_harmonic：逐年结果 zarr
RESULTS_ADAPTIVE_DIR = os.path.join(BASE_OUTPUT_DIR, "results_adaptive")  # 05_reconstruct_adaptive：结果
TIF_OUTPUT_DIR    = os.path.join(BASE_OUTPUT_DIR, "tif")           # 13_export_tif：导出 tif
LS_DIR            = os.path.join(INTERMEDIATE_DIR, "_L10_registered")  # 06_write_landsat：Landsat 配准影像

# 格网设置
GRID_SIZE = 10000  # 10km

# 过境时间（固定为02:40）
OVERPAST_HOUR = 2
OVERPAST_MIN = 40

# 时间范围
START_DATE = [2024, 1, 1]
END_DATE = [2025, 12, 31]

# TMD潮汐模型路径（外部安装，随机器不同；可用环境变量 TMD_MODEL_PATH 覆盖）
MODEL_PATH = os.environ.get("TMD_MODEL_PATH", r"F:\TMD\DATA\Model_ChinaSea")
