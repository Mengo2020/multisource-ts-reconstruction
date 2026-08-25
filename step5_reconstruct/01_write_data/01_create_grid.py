# -*- coding: utf-8 -*-
"""
01_create_grid.py

基于 config.py 的 ROI_BBOX_UTM 和 GRID_SIZE 划分规则格网，
输出格网文件，只包含标识ID和空间范围。

输出字段：
  - grid_id:    格网唯一编码 (格式: "G_{row:03d}_{col:03d}")
  - row:        格网在潮汐模型中的行号（1-based）
  - col:        格网在潮汐模型中的列号（1-based）
  - left:       格网左边界 UTM X
  - right:      格网右边界 UTM X
  - bottom:     格网下边界 UTM Y
  - top:        格网上边界 UTM Y

依赖：
    pip install numpy pandas
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# 添加上上级目录以导入 config
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import ROI_BBOX_UTM, GRID_SIZE


def generate_grid(
    bbox: dict,
    grid_size: int,
    output_path: str = None,
) -> pd.DataFrame:
    """
    划分规则格网，返回格网信息 DataFrame

    参数:
        bbox: {"left", "right", "bottom", "top"} UTM 坐标
        grid_size: 格网大小（米）
        output_path: 可选，输出 CSV 路径

    返回:
        df: 格网信息表
    """
    left = bbox["left"]
    right = bbox["right"]
    bottom = bbox["bottom"]
    top = bbox["top"]

    # 计算格网边界
    x_edges = np.arange(left, right + grid_size, grid_size)
    y_edges = np.arange(bottom, top + grid_size, grid_size)

    n_cols = len(x_edges) - 1
    n_rows = len(y_edges) - 1

    if n_cols <= 0 or n_rows <= 0:
        print(f"  [INFO] 区域范围小于一个格网，使用单个格网")
        n_cols = max(n_cols, 1)
        n_rows = max(n_rows, 1)
        x_edges = np.array([left, right])
        y_edges = np.array([bottom, top])

    print(f"  格网划分: {n_rows}行 × {n_cols}列 = {n_rows * n_cols} 格网")

    # 构建每个格网的信息
    records = []

    for r in range(n_rows):
        y0 = y_edges[r]
        y1 = y_edges[r + 1]

        for c in range(n_cols):
            x0 = x_edges[c]
            x1 = x_edges[c + 1]

            records.append({
                "grid_id": f"G_{r+1:03d}_{c+1:03d}",
                "row": r + 1,       # 1-based
                "col": c + 1,       # 1-based
                "left": round(x0, 2),
                "right": round(x1, 2),
                "bottom": round(y0, 2),
                "top": round(y1, 2),
            })

    df = pd.DataFrame(records)

    # 输出
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False, encoding="utf-8")
        print(f"\n格网文件已保存: {output_path}")

    return df


def main():
    print("=" * 60)
    print("01 生成格网")
    print("=" * 60)

    print(f"\n输入参数:")
    print(f"  BBOX: {ROI_BBOX_UTM}")
    print(f"  GRID_SIZE: {GRID_SIZE} m")

    output_path = os.path.join(os.path.dirname(__file__), "tide_grid.csv")

    df = generate_grid(
        bbox=ROI_BBOX_UTM,
        grid_size=GRID_SIZE,
        output_path=output_path,
    )

    print(f"\n格网列表:")
    for _, row in df.iterrows():
        print(f"  {row['grid_id']}: "
              f"范围=[{row['left']:.0f}, {row['right']:.0f}, "
              f"{row['bottom']:.0f}, {row['top']:.0f}]")

    print(f"\n✅ 完成！共 {len(df)} 个格网")


if __name__ == "__main__":
    main()