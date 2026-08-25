# -*- coding: utf-8 -*-
"""
02数据预处理 - 自动计算统一ROI（修正版）

算法逻辑：
1. 扫描所有影像（包括 S10、S20、L15、L30、S2_mask、L30_mask）
2. 计算空间交集（Left取max, Right取min, Bottom取max, Top取min）
3. 以L30为基准，每个边界分别试 0m 和 30m 两个偏移位置
   Left/Bottom: L30基准 + offset（往大走）
   Right/Top:    L30基准 + offset（offset负，往小走）
4. 候选边界必须落在交集范围内，且与每张影像的对应边界之差能被该影像的**真实分辨率**整除
   （分辨率直接从影像文件读取，不再硬编码，确保所有影像类型都参与检查）
5. 若两次尝试均失败，边界回退为交集边界的 60m 对齐值
"""
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import rasterio
import math

# 添加当前目录到路径
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    S10_INPUT, S20_INPUT, L30_INPUT,
    S2_MASK_INPUT, L30_MASK_INPUT,
    L15_INPUT,
    TARGET_EPSG
)


def get_image_info(image_path: str) -> Optional[Dict]:
    """读取单张影像的空间信息和真实分辨率（像素大小）"""
    try:
        with rasterio.open(image_path) as src:
            bounds = src.bounds
            crs = src.crs
            # 取 x 方向像元大小作为影像分辨率（假设为方形像素）
            res = abs(src.res[0])

            if str(crs) != TARGET_EPSG:
                print(f"  [WARN] {os.path.basename(image_path)} 坐标系不是{TARGET_EPSG}")

            return {
                'left': bounds.left,
                'bottom': bounds.bottom,
                'right': bounds.right,
                'top': bounds.top,
                'crs': str(crs),
                'res': res                    # 影像真实分辨率
            }
    except Exception as e:
        print(f"  [ERROR] 读取{os.path.basename(image_path)}失败: {e}")
        return None


def get_directory_images(directory: str) -> List[str]:
    """获取目录下所有tif文件（排除小于1KB的无效文件）"""
    if not os.path.exists(directory):
        return []
    return [
        str(p) for p in Path(directory).glob('*.tif')
        if p.stat().st_size > 1024
    ]


def calculate_intersection(all_bounds: List[Dict]) -> Optional[Dict]:
    """
    计算所有影像的空间交集
    Left  取max（最靠右）
    Right 取min（最靠左）
    Bottom取max（最靠上）
    Top   取min（最靠下）
    """
    if not all_bounds:
        return None

    lefts = [b['left'] for b in all_bounds]
    bottoms = [b['bottom'] for b in all_bounds]
    rights = [b['right'] for b in all_bounds]
    tops = [b['top'] for b in all_bounds]

    intersection = {
        'left': max(lefts),
        'bottom': max(bottoms),
        'right': min(rights),
        'top': min(tops)
    }

    if intersection['right'] <= intersection['left'] or \
       intersection['top'] <= intersection['bottom']:
        return None

    return intersection


def check_boundary_aligned(boundary_name: str, boundary_value: float,
                           all_bounds: List[Dict]) -> bool:
    """
    检查候选ROI边界是否与所有影像的对应边界对齐。
    对齐条件：影像边界到ROI边界的距离（diff）能被该影像的**真实分辨率**整除，
    从而保证裁剪时所有影像的像元网格完全重合，无需重采样。
    
    现在使用从影像文件读取的真实分辨率，因此 S2_mask、L30_mask 等任意类型都会被纳入检查。
    """
    tolerance = 0.1
    for b in all_bounds:
        res = b.get('res')                 # 从元数据中取分辨率
        if res is None:
            continue                       # 无法获取分辨率时跳过（保守处理）
        img_boundary = b[boundary_name]
        diff = abs(img_boundary - boundary_value)
        rem = diff % res
        if not (rem < tolerance or abs(rem - res) < tolerance):
            return False
    return True


def find_roi_by_l30_strategy(intersection: Dict, all_bounds: List[Dict]) -> Optional[Dict]:
    """
    以 L30 原始边界为基准，寻找统一 ROI。
    策略：
    1. 取第一张 L30 的原始边界（不做网格对齐）。
    2. 对每条边，计算让 L30 边界进入交集的最小 30m 步数 n（向上取整）。
    3. 依次尝试候选值：基准 + sign * n*30  和  基准 + sign * (n+1)*30，
       这两个候选都保证在交集内。
    4. 第一个对齐所有影像（含掩膜）的候选直接采用；
       如果两个都不对齐，回退为交集边界的 60m 对齐值。
    5. 因 60m 是分辨率的公倍数，n+2 与 n 的对齐性完全相同，故不再尝试。
    """
    l30_bounds = [b for b in all_bounds if b.get('name', '').startswith('L30')]

    l30 = l30_bounds[0]
    l30_left, l30_bottom = l30['left'], l30['bottom']
    l30_right, l30_top = l30['right'], l30['top']

    print(f"\n  L30 原始边界（基准）:")
    print(f"    Left: {l30_left:.1f}, Bottom: {l30_bottom:.1f}, Right: {l30_right:.1f}, Top: {l30_top:.1f}")

    # 四条边的搜索参数
    edges = [
        ('left',   l30_left,   intersection['left'],   +1),
        ('bottom', l30_bottom, intersection['bottom'], +1),
        ('right',  l30_right,  intersection['right'],  -1),
        ('top',    l30_top,    intersection['top'],    -1)
    ]

    best = {}
    for name, base, inter, sign in edges:
        print(f"\n  边界 {name}: L30={base:.1f}, 交集={inter:.1f}")

        # 需要移动的距离（正值）
        d = inter - base if sign == +1 else base - inter
        n0 = 0 if d <= 0 else math.ceil(d / 30)   # 最小步数

        # 最多检查两个候选：n0 和 n0+1
        candidates_tried = []
        for n in (n0, n0 + 1):
            candidate = base + sign * n * 30
            # 检查是否仍在交集内（left 候选 >= inter_left 即满足，更大也满足；bottom 候选 >= inter_bottom 满足，更大也满足）
            # 因此这两个候选一定满足对应边界条件，无需额外判断
            print(f"    尝试偏移 {sign*n*30:+6.0f}m -> {candidate:.1f}", end='')
            if check_boundary_aligned(name, candidate, all_bounds):
                print("  ✓ 对齐")
                best[name] = candidate
                break
            else:
                print("  不对齐")
                candidates_tried.append(candidate)
        else:
            # 两个候选都不行，回退
            print(f"    [WARN] 两个候选均未对齐，回退至60m取整")

    # 回退处理
    if 'left' not in best:
        best['left'] = np.ceil(intersection['left'] / 60) * 60
        print(f"  Left 回退 -> {best['left']:.1f}")
    if 'bottom' not in best:
        best['bottom'] = np.ceil(intersection['bottom'] / 60) * 60
        print(f"  Bottom 回退 -> {best['bottom']:.1f}")
    if 'right' not in best:
        best['right'] = np.floor(intersection['right'] / 60) * 60
        print(f"  Right 回退 -> {best['right']:.1f}")
    if 'top' not in best:
        best['top'] = np.floor(intersection['top'] / 60) * 60
        print(f"  Top 回退 -> {best['top']:.1f}")

    return {
        'left': best['left'],
        'bottom': best['bottom'],
        'right': best['right'],
        'top': best['top']
    }


def update_config_roi(roi: Dict, config_path: str = None):
    """更新config.py中的ROI_BBOX_UTM配置"""
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), 'config.py')

    with open(config_path, 'r', encoding='utf-8') as f:
        content = f.read()

    roi_str = f"""ROI_BBOX_UTM = {{
    "left": {roi['left']:.1f},
    "bottom": {roi['bottom']:.1f},
    "right": {roi['right']:.1f},
    "top": {roi['top']:.1f}
}}"""

    import re
    pattern = r'ROI_BBOX_UTM\s*=\s*\{[^}]+\}'
    new_content = re.sub(pattern, roi_str, content, flags=re.DOTALL)

    with open(config_path, 'w', encoding='utf-8') as f:
        f.write(new_content)

    print(f"\n✓ 已更新config.py中的ROI_BBOX_UTM")


def main():
    print("=" * 80)
    print("02数据预处理 - 自动计算统一ROI（修正版：真实分辨率，含掩膜）")
    print("=" * 80)
    print("\n算法逻辑：")
    print("  1. 扫描所有影像，读取真实分辨率")
    print("  2. 计算空间交集")
    print("  3. 以L30为基准，每个边界试0m和30m两个偏移")
    print("  4. 检查候选边界与每张影像的偏移能被其分辨率整除")


    # 第一步：扫描所有影像
    print("\n[1/3] 扫描所有影像范围...")

    directories = {
        'S10': S10_INPUT,
        'S20': S20_INPUT,
        'L30': L30_INPUT,
        'S2_mask': S2_MASK_INPUT,
        'L30_mask': L30_MASK_INPUT,
        'L15': L15_INPUT
    }

    all_bounds = []

    for name, directory in directories.items():
        print(f"\n  扫描 {name}...")
        images = get_directory_images(directory)

        if not images:
            print(f"    [WARN] {directory} 下未找到影像")
            continue

        print(f"    找到 {len(images)} 张影像")

        for i, img_path in enumerate(images):
            bounds = get_image_info(img_path)
            if bounds:
                bounds['name'] = name          # 保留类型标签（便于调试）
                all_bounds.append(bounds)
            break   # 每个目录只取第一张

    if not all_bounds:
        print("\n[ERROR] 未找到任何有效影像")
        sys.exit(1)

    print(f"\n  共扫描 {len(all_bounds)} 张影像的范围")

    # 第二步：计算交集
    print("\n[2/3] 计算空间交集...")
    intersection = calculate_intersection(all_bounds)

    if not intersection:
        print("\n[ERROR] 所有影像没有空间交集！")
        sys.exit(1)

    print("\n  原始交集:")
    print(f"    Left:   {intersection['left']:.3f}")
    print(f"    Bottom: {intersection['bottom']:.3f}")
    print(f"    Right:  {intersection['right']:.3f}")
    print(f"    Top:    {intersection['top']:.3f}")

    # 第三步：用L30策略找对齐位置（现在包含掩膜）
    print("\n[3/3] 用L30策略寻找对齐位置（含S2_mask、L30_mask）...")
    aligned_roi = find_roi_by_l30_strategy(intersection, all_bounds)

    print("\n  最终对齐ROI:")
    print(f"    Left:   {aligned_roi['left']:.1f}")
    print(f"    Bottom: {aligned_roi['bottom']:.1f}")
    print(f"    Right:  {aligned_roi['right']:.1f}")
    print(f"    Top:    {aligned_roi['top']:.1f}")

    # 更新配置文件
    update_config_roi(aligned_roi)

    print("\n" + "=" * 80)
    print("完成！ROI已找到最优对齐位置（所有影像，含掩膜）")
    print("\n现在可以运行:")
    print("  python 01_process_masks.py")
    print("  python 02_process_optical.py")
    print("=" * 80)


if __name__ == "__main__":
    main()