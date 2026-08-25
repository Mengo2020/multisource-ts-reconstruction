# -*- coding: utf-8 -*-
"""
Sentinel-2 云掩膜下载工具 (GEE Python API)
==========================================

按 config.py 中的 UTM BBOX / 时间范围,自动批量:
  S2_mask - 每日云概率掩膜 (10 m, byte)
            来源: COPERNICUS/S2_SR_HARMONIZED
            云概率: GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED 的 'cs' 波段

核心约定:
  0 = 无效像素（云、无数据）
  1 = 有效像素

使用方法:
  cd e:/BBBliucheng/step1_download
  python download_s2_mask.py --limit 10
  python download_s2_mask.py --threshold 0.4
"""

import argparse
import csv
import io
import json
import os
import sys
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    BBOX_UTM, START_DATE, END_DATE,
    S2_MASK_DIR,
    utm_to_wgs84_bbox_dict,
    MAX_RETRIES, RETRY_DELAY,
)

from concurrent.futures import ThreadPoolExecutor, as_completed


try:
    import ee
except ImportError:
    print("缺少 earthengine-api,请执行:")
    print(r"  D:\anaconda3\envs\pytorch\python.exe -m pip install earthengine-api")
    sys.exit(1)


# ============================= 工具函数 =============================

GEE_PROJECT_DEFAULT = os.environ.get("EE_PROJECT_ID", "ee-caiaer810")
GEE_ASSET_FOLDER = os.environ.get(
    "EE_ASSET_FOLDER",
    "projects/ee-caiaer810/assets/bbb_s2mask",
)

# 云概率阈值 (cs 字段, 0-1). > 阈值 视为云,生成 mask=1
DEFAULT_THRESHOLD = 0.5

# 目标投影
TARGET_PROJECTION = "EPSG:32651"


def _ee_initialize():
    if not GEE_PROJECT_DEFAULT:
        return False, (
            "未设置 EE_PROJECT_ID. 请先:\n"
            "  setx EE_PROJECT_ID your-gcp-project-id\n"
            "再重开 cmd 窗口."
        )
    try:
        ee.Initialize(project=GEE_PROJECT_DEFAULT)
        return True, GEE_PROJECT_DEFAULT
    except Exception as e:
        return False, str(e)


def get_utm_rectangle():
    bb = utm_to_wgs84_bbox_dict(BBOX_UTM)
    return ee.Geometry.Rectangle(
        [bb["lon_min"], bb["lat_min"], bb["lon_max"], bb["lat_max"]]
    )


def daterange(start, end):
    s = datetime.strptime(start, "%Y-%m-%d")
    e = datetime.strptime(end, "%Y-%m-%d")
    out, cur = [], s
    while cur <= e:
        out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


# ============================= S2 处理函数 =============================

def s2_collection_for_date(date_str):
    """S2 SR Harmonized 当日覆盖 AOI 的所有景."""
    return (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(get_utm_rectangle())
        .filterDate(date_str, ee.Date(date_str).advance(1, "day"))
    )


def add_cloud_band(s2_image):
    """
    给 S2 影像加上 'cs' (cloud probability 0-1) 波段.
    数据源: GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED
    """
    cloud_img = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filter(ee.Filter.eq("system:index", s2_image.get("system:index")))
        .first()
    )
    return s2_image.addBands(cloud_img.select(["cs"]))


def generate_s2_cloud_mask(image, threshold):
    """
    把 'cs' 波段转成 0/1 字节掩膜:
      - mask = 0  → 无效/云 (cs <= threshold 或 B4 <= 0)
      - mask = 1  → 有效/晴空 (cs > threshold 且 B4 > 0)
    """
    cs = image.select("cs")

    # cs > threshold → 晴空 → 有效
    # cs <= threshold → 云/遮挡 → 无效
    clear_mask = cs.gt(threshold)
    valid_data_mask = image.select("B4").gt(0)
    final_mask = clear_mask.And(valid_data_mask).byte()

    return final_mask.reproject(crs=TARGET_PROJECTION, scale=10)


# ============================= 下载函数 =============================

def _get_download_url(image, scale, name):
    params = {
        "name": name,
        "scale": scale,
        "region": get_utm_rectangle(),
        "crs": TARGET_PROJECTION,
        "format": "GEO_TIFF",
    }
    return image.getDownloadURL(params)


def download_image_direct(image, scale, name, out_dir, proxies=None):
    out_path = Path(out_dir) / (name + ".tif")
    if out_path.exists() and out_path.stat().st_size > 1024:
        print("  [SKIP] " + out_path.name + " 已存在")
        return out_path

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            url = _get_download_url(image, scale, name)
        except Exception as e:
            print("  [WARN] " + name + ": getDownloadURL 失败 - " + str(e)[:200])
            return None

        try:
            with requests.get(url, stream=True, timeout=300, proxies=proxies) as r:
                r.raise_for_status()
                content = r.content
            if content[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(content)) as zf:
                    for member in zf.namelist():
                        if member.endswith(".tif"):
                            with zf.open(member) as src, open(out_path, "wb") as dst:
                                dst.write(src.read())
                                return out_path
                print("  [FAIL] " + name + ": zip 内未找到 tif")
                return None
            with open(out_path, "wb") as f:
                f.write(content)
            return out_path
        except Exception as e:
            if out_path.exists():
                out_path.unlink()
            if attempt < MAX_RETRIES:
                wait = RETRY_DELAY * (2 ** (attempt - 1))
                print("  [RETRY] " + name + " 第 " + str(attempt) + "/" + str(MAX_RETRIES) +
                      " 次失败, " + str(wait) + "s 后重试")
                import time as _t
                _t.sleep(wait)
            else:
                print("  [FAIL] " + name + " 重试 " + str(MAX_RETRIES) + " 次后仍失败: " + str(e)[:200])
                return None
    return None


# ============================= 策略 2: Export.toAsset =============================

def submit_asset_task(image, asset_id, description, scale=10):
    task = ee.batch.Export.image.toAsset(
        image=image,
        description=description,
        assetId=asset_id,
        scale=scale,
        crs=TARGET_PROJECTION,
        region=get_utm_rectangle(),
        maxPixels=1e13,
    )
    task.start()
    return task


def wait_for_task(task, label="task", poll=15, max_wait=900):
    t0 = time.time()
    while True:
        status = task.status()
        s = status.get("state", "UNKNOWN")
        if s in ("COMPLETED", "FAILED", "CANCELLED"):
            return status
        if time.time() - t0 > max_wait:
            print("  [TIMEOUT] " + label + ": 等待超过 " + str(max_wait) + "s, 状态=" + s)
            return status
        time.sleep(poll)


# ============================= 主流程 =============================

def run_one_date(date_str, strategy="direct", asset_root=None, threshold=DEFAULT_THRESHOLD, proxies=None):
    print("\n=== " + date_str + " ===")
    ic = s2_collection_for_date(date_str)
    size = ic.size().getInfo()
    if size == 0:
        print("  无 S2 影像")
        return {}

    # 给每张 S2 影像加 cs 波段
    ic_with_cs = ic.map(add_cloud_band)
    mosaic = ic_with_cs.mosaic()
    mask_img = generate_s2_cloud_mask(mosaic, threshold)

    date_tag = date_str.replace("-", "")
    out = {}
    name = date_tag

    if strategy == "direct":
        p = download_image_direct(mask_img, 10, name, S2_MASK_DIR, proxies=proxies)
    else:
        asset_id = asset_root + "/" + name
        task = submit_asset_task(mask_img, asset_id, name, scale=10)
        status = wait_for_task(task, label=name, max_wait=900)
        if status.get("state") != "COMPLETED":
            print("  [FAIL] " + name + ": Asset 导出失败 - " + str(status))
            return {}
        p = download_image_direct(ee.Image(asset_id), 10, name, S2_MASK_DIR, proxies=proxies)

    if p:
        out["s2_mask"] = str(p)
    return out



# ============================= 失败日期记录 + 重跑 =============================

def read_failed_dates(path):
    if not os.path.isfile(path):
        print("[WARN] 失败列表 " + path + " 不存在, 走正常流程")
        return None
    dates = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and len(line) >= 8 and line[:8].isdigit():
                dates.add(line[:8])
    print("[INFO] 从 " + path + " 读到 " + str(len(dates)) + " 个待重跑日期")
    return dates


def write_failed_dates(path, failed_dates):
    with open(path, "w", encoding="utf-8") as f:
        for d in sorted(failed_dates):
            f.write(d + chr(10))
    print("[INFO] 失败日期已写入 " + path + " (共 " + str(len(failed_dates)) + " 天)")


def write_failed_details_csv(path, failed_records):
    if not failed_records:
        return
    csv_file_exists = os.path.exists(path)
    with open(path, "a" if csv_file_exists else "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "date_str", "error_type", "error_message"])
        if not csv_file_exists:
            writer.writeheader()
        for record in failed_records:
            writer.writerow(record)
    print("[INFO] 失败详情已写入 " + path)



def run_one_date_wrapped(date_str, strategy, asset_root, threshold, proxies):
    result = run_one_date(
        date_str, strategy=strategy, asset_root=asset_root,
        threshold=threshold, proxies=proxies,
    )
    return date_str, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=["direct", "asset"], default="direct",
                        help="下载策略: direct=getDownloadURL直拉; asset=先Export.toAsset再下载")
    parser.add_argument("--limit", type=int, default=0,
                        help="只处理前 N 天 (0 表示全部). 测试时可设小值.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="云概率阈值 (cs > threshold 视为云). 默认 0.5")
    parser.add_argument("--asset-folder", default=GEE_ASSET_FOLDER,
                        help="Export.toAsset 时的资产根目录 (仅 strategy=asset 用)")
    parser.add_argument("--retry-failed", default="",
                        help="失败日期列表文件, 只重跑这些日期. 格式 YYYYMMDD, 一行一个")
    parser.add_argument("--failed-log", default="",
                        help="本次失败日期txt输出路径")
    parser.add_argument("--failed-csv", default="",
                        help="本次失败详情csv输出路径")
    args = parser.parse_args()

    retry_set = None
    if args.retry_failed:
        retry_set = read_failed_dates(args.retry_failed)
        if retry_set is None:
            retry_set = set()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.failed_log:
        failed_log_path = args.failed_log
    else:
        failed_log_path = os.path.join(S2_MASK_DIR, f"failed_S2mask_{timestamp}.txt")
    if args.failed_csv:
        failed_csv_path = args.failed_csv
    else:
        failed_csv_path = os.path.join(S2_MASK_DIR, f"failed_S2mask_{timestamp}.csv")

    # === 代理: 仅当设置 USE_PROXY=1 时启用 ===
    use_proxy = os.environ.get("USE_PROXY", "0") == "1"
    proxies = (
        {"http": "http://127.0.0.1:7897", "https": "http://127.0.0.1:7897"}
        if use_proxy else None
    )
    print(f"[debug] proxies enabled: {use_proxy}")

    print("=" * 80)
    print("Sentinel-2 云掩膜下载 - GEE Python API")
    print(f"  时间      : {START_DATE}  ~  {END_DATE}")
    print(f"  AOI       : {BBOX_UTM}")
    print(f"  策略      : {args.strategy}")
    print(f"  阈值      : cs > {args.threshold} 视为云 (mask=1)")
    print(f"  输出目录  : {S2_MASK_DIR}")
    if args.strategy == "asset":
        print(f"  Asset 根  : {args.asset_folder}")
    print("=" * 80)

    ok, info = _ee_initialize()
    if not ok:
        print("GEE 初始化失败!")
        print(f"  原因: {info}")
        sys.exit(2)
    print(f"GEE 已初始化 (project={info})")

    dates = daterange(START_DATE, END_DATE)
    if args.limit > 0:
        dates = dates[: args.limit]
    if retry_set is not None:
        dates = [d for d in dates if d.replace("-", "") in retry_set]
        print("重跑模式: 待处理 " + str(len(dates)) + " 天")
    print(f"开始处理 {len(dates)} 天 ...")

    stats = {"s2_mask": 0, "no_data_days": 0}
    failed_dates = set()
    failed_records = []
    no_data_dates = set()  # 记录第一轮标记为no_data的日期

    # === 第一轮: 并发处理 ===
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_to_date = {
            executor.submit(
                run_one_date_wrapped, d,
                strategy=args.strategy, asset_root=args.asset_folder,
                threshold=args.threshold, proxies=proxies,
            ): d
            for d in dates
        }
        with tqdm(total=len(dates), desc="日期进度", unit="天", ascii=True) as pbar:
            for future in as_completed(future_to_date):
                date_str, result = future.result()
                if not result:
                    stats["no_data_days"] += 1
                    no_data_dates.add(date_str.replace("-", ""))
                    failed_records.append({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "date_str": date_str,
                        "error_type": "No Data",
                        "error_message": "No Sentinel-2 data for this date"
                    })
                else:
                    for k in ("s2_mask",):
                        if k in result:
                            stats[k] += 1
                if not result or "s2_mask" not in result:
                    failed_dates.add(date_str.replace("-", ""))
                pbar.update(1)

    # === 两轮重跑: 只重跑失败日期 ===
    RETRY_ROUNDS = 2
    for round_idx in range(1, RETRY_ROUNDS + 1):
        if not failed_dates:
            break
        print(f"\n{'=' * 80}")
        print(f"重跑失败日期 第 {round_idx}/{RETRY_ROUNDS} 轮, 共 {len(failed_dates)} 天")
        print("=" * 80)
        still_failed = set()
        dates_to_retry = [d for d in dates if d.replace("-", "") in failed_dates]
        # 清空之前的失败记录，因为现在要重跑
        failed_records[:] = [r for r in failed_records if r["date_str"].replace("-", "") not in failed_dates]
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_to_date = {
                executor.submit(
                    run_one_date_wrapped, d,
                    strategy=args.strategy, asset_root=args.asset_folder,
                    threshold=args.threshold, proxies=proxies,
                ): d
                for d in dates_to_retry
            }
            with tqdm(total=len(dates_to_retry), desc="重跑进度", unit="天", ascii=True) as pbar:
                for future in as_completed(future_to_date):
                    date_str, result = future.result()
                    if not result or "s2_mask" not in result:
                        still_failed.add(date_str.replace("-", ""))
                        failed_records.append({
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "date_str": date_str,
                            "error_type": "Failed After Retry",
                            "error_message": "Failed to download or process"
                        })
                    else:
                        for k in ("s2_mask",):
                            if k in result:
                                # 如果之前是no_data，现在成功了，减少no_data_days
                                date_key = date_str.replace("-", "")
                                if date_key in no_data_dates:
                                    stats["no_data_days"] -= 1
                                    no_data_dates.remove(date_key)
                                stats[k] += 1
                    pbar.update(1)
        failed_dates = still_failed

    if failed_dates:
        write_failed_dates(failed_log_path, failed_dates)
    if failed_records:
        write_failed_details_csv(failed_csv_path, failed_records)

    print("\n" + "=" * 80)
    print("完成. 统计:")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("=" * 80)


if __name__ == "__main__":
    main()
