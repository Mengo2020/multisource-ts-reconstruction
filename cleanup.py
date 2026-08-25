# -*- coding: utf-8 -*-
"""
全流程中间文件清理工具。

流水线中每完成一个 step，其上游的原始/中间产物即被后续产物取代，
可安全删除以释放磁盘空间。本脚本按“阶段”删除对应文件。

阶段语义：`--stage N` = 第 N 步已经完成，可删其上游中间产物。

用法：
    python cleanup.py                  # 预览全流程结束后可删的全部文件（dry-run）
    python cleanup.py --stage 2        # 预览 step2 完成后可删的文件
    python cleanup.py --stage 3 --yes  # 真正删除 step3 完成后可删的文件
    python cleanup.py --stage all --yes

安全：默认只预览（不删），必须显式加 --yes 才真正删除。
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project_config import (RAW_DIR, PREPROCESS_DIR, FUSION_DIR,
                            INTERMEDIATE_DIR, RECONSTRUCT_DIR)

# project_config 里的路径是字符串，这里统一转成 Path 便于 `/` 拼接与 glob
RAW_DIR = Path(RAW_DIR)
PREPROCESS_DIR = Path(PREPROCESS_DIR)
FUSION_DIR = Path(FUSION_DIR)
INTERMEDIATE_DIR = Path(INTERMEDIATE_DIR)
RECONSTRUCT_DIR = Path(RECONSTRUCT_DIR)

# 每个阶段可安全删除的上游中间产物
#   dirs  : 直接删除的目录
#   globs : (父目录, 文件名通配)，匹配到的单个文件
STAGE_RULES = {
    2: {
        "desc": "step2 完成后 → 清理 step1 原始下载（已被预处理影像取代）",
        "dirs": [RAW_DIR / "S10", RAW_DIR / "S20", RAW_DIR / "S2_mask",
                 RAW_DIR / "L15", RAW_DIR / "L30", RAW_DIR / "L30_mask"],
        "globs": [],
    },
    3: {
        "desc": "step3 完成后 → 清理 step2 预处理光学 + step3 融合中间产物",
        "dirs": [PREPROCESS_DIR / "S10", PREPROCESS_DIR / "S20",
                 PREPROCESS_DIR / "L30", PREPROCESS_DIR / "L15",
                 FUSION_DIR / "sr", FUSION_DIR / "PAN", FUSION_DIR / "AD"],
        "globs": [],
    },
    4: {
        "desc": "step4 完成后 → 清理融合结果/掩膜 + step4 中间处理临时产物",
        "dirs": [FUSION_DIR / "S10", FUSION_DIR / "L10",
                 PREPROCESS_DIR / "S2_mask", PREPROCESS_DIR / "L30_mask",
                 INTERMEDIATE_DIR / "_L10_registered",
                 INTERMEDIATE_DIR / "_cloud_free",
                 INTERMEDIATE_DIR / "L30_mask_10m"],
        "globs": [(INTERMEDIATE_DIR, "S2_*_median.tif"),
                  (INTERMEDIATE_DIR, "L10_*_median.tif")],
    },
    5: {
        "desc": "step5 完成后 → 清理中间时间序列 + 移云中间 zarr",
        "dirs": [INTERMEDIATE_DIR / "TS", RECONSTRUCT_DIR / "zarr_cleaned"],
        "globs": [],
    },
}


def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def format_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def collect_targets(stage: int):
    rule = STAGE_RULES[stage]
    dirs, files = [], []
    for d in rule["dirs"]:
        if d.exists():
            dirs.append(d)
    for parent, pattern in rule["globs"]:
        if parent.exists():
            files.extend(sorted(parent.glob(pattern)))
    return rule["desc"], dirs, files


def main():
    ap = argparse.ArgumentParser(description="全流程中间文件清理")
    ap.add_argument("--stage", type=str, default="all",
                    help="清理到哪个阶段：2/3/4/5/all（默认 all = 全流程结束后）")
    ap.add_argument("--yes", action="store_true", help="真正删除（缺省仅预览）")
    args = ap.parse_args()

    if args.stage == "all":
        stages = sorted(STAGE_RULES)
    else:
        try:
            stage = int(args.stage)
        except ValueError:
            sys.exit("--stage 只能是 2/3/4/5/all")
        if stage not in STAGE_RULES:
            sys.exit("--stage 只能是 2/3/4/5/all（阶段 1 无可删文件）")
        stages = [stage]

    total = 0
    for s in stages:
        desc, dirs, files = collect_targets(s)
        size = sum(dir_size(d) for d in dirs) + \
               sum(f.stat().st_size for f in files if f.exists())
        print(f"\n[阶段 {s}] {desc}")
        print(f"  可释放约 {format_size(size)}")
        action = "[删除]" if args.yes else "[DRY-RUN] 将删除"
        for d in dirs:
            print(f"  {action} 目录 {d}")
        for f in files:
            print(f"  {action} 文件 {f}")

        if args.yes:
            for d in dirs:
                shutil.rmtree(d, ignore_errors=True)
            for f in files:
                try:
                    f.unlink()
                except OSError:
                    pass
        total += size

    if not args.yes:
        print("\n（dry-run）未删除任何文件。确认无误后加 --yes 真正执行。")
    else:
        print(f"\n清理完成，共释放约 {format_size(total)}。")


if __name__ == "__main__":
    main()
