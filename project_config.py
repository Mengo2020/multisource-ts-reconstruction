# -*- coding: utf-8 -*-
"""
项目总配置 —— 全流程唯一的数据根与目录链。

数据根默认相对项目根（<项目根>\\data），随项目整体迁徙；
也可用环境变量 BBB_DATA_ROOT 指向已有数据盘（如 F:\\大论文_自动化运行），
此时无需搬动现有数据。切换测试/正式区域只需改下面的 MODE。
"""
import os
from pathlib import Path

# ============================= 项目根 / 数据根 / 模式 =============================
# 项目根目录 = 本项目代码所在目录（随迁徙自动跟随）
PROJECT_ROOT = Path(__file__).resolve().parent

# 数据根：默认 <项目根>\data；可用环境变量 BBB_DATA_ROOT 覆盖
#   setx BBB_DATA_ROOT F:\大论文_自动化运行     # 指向已有数据盘（Windows）
#   export BBB_DATA_ROOT=/data/xxx              # Linux/Mac
DATA_ROOT = Path(os.environ.get("BBB_DATA_ROOT", str(PROJECT_ROOT / "data")))

MODE = "test"                          # "test"=九段沙小区域 / "prod"=长江口完整区

# 统一投影
TARGET_EPSG = "EPSG:32651"             # UTM Zone 51N

# ============================= 各步目录链 =============================
# 每一步的输出目录 = 下一步的输入目录
RAW_DIR          = DATA_ROOT / ("测试影像" if MODE == "test" else "正式数据")  # step1 输出
PREPROCESS_DIR   = DATA_ROOT / "预处理影像"     # step2 输出
FUSION_DIR       = DATA_ROOT / "时空融合"       # step3 输出
INTERMEDIATE_DIR = DATA_ROOT / "中间处理"       # step4 输出
RECONSTRUCT_DIR  = DATA_ROOT / "时间序列重建"   # step5 输出


if __name__ == "__main__":
    print(f"PROJECT_ROOT     = {PROJECT_ROOT}")
    print(f"DATA_ROOT        = {DATA_ROOT}")
    print(f"  (环境变量 BBB_DATA_ROOT 可覆盖数据根；当前未设置时默认 <项目根>\\data)")
    print(f"MODE             = {MODE}")
    print(f"TARGET_EPSG      = {TARGET_EPSG}")
    print(f"RAW_DIR          = {RAW_DIR}")
    print(f"PREPROCESS_DIR   = {PREPROCESS_DIR}")
    print(f"FUSION_DIR       = {FUSION_DIR}")
    print(f"INTERMEDIATE_DIR = {INTERMEDIATE_DIR}")
    print(f"RECONSTRUCT_DIR  = {RECONSTRUCT_DIR}")
