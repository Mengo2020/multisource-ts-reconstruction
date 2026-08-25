# -*- coding: utf-8 -*-
"""
Sentinel-2 L2A 下载工具（按日期处理+多景镶嵌版）
流程：搜索 → 按日期分组 → 下载该日期所有景JP2 → 镶嵌 → 裁剪 → 转TIFF → 删除JP2
"""
import argparse
import csv
import os
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import urllib3
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.windows import from_bounds, Window
import shutil
import gc
from tqdm import tqdm

# 允许 config 直接 import
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    BBOX_UTM, START_DATE, END_DATE, MAX_RETRIES, RETRY_DELAY,
    CHUNK_SIZE, MIN_FILE_SIZE, S2_MAX_CLOUD_COVER,
    S10_BANDS, S20_BANDS, S10_DIR, S20_DIR,
    RODA_BASE_URL, RODA_TILES_PREFIX, RODA_AWS_INDEX,
    TOKEN_URL, CATALOGUE_URL,
    CDSE_USER, CDSE_PASSWORD, utm_to_wgs84_polygon, MAX_WORKERS,
)

# === 代理：仅当设置 USE_PROXY=1 时启用 ===
USE_PROXY = os.environ.get("USE_PROXY", "0") == "1"
PROXIES = {
    "http": "http://127.0.0.1:7897",
    "https": "http://127.0.0.1:7897",
} if USE_PROXY else None
print(f"[debug] proxies enabled: {USE_PROXY}")

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
warnings.filterwarnings('ignore', message='Unverified HTTPS request')

# S2 L2A baseline 04.00 自 2022-01-25 起引入 -0.1 偏移
S2_OFFSET_DATE = "20220125"
TARGET_EPSG = "EPSG:32651"


# ============================= 下载相关函数 =============================

def create_session() -> requests.Session:
    session = requests.Session()
    retry_strategy = Retry(
        total=MAX_RETRIES,
        backoff_factor=RETRY_DELAY,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(
        max_retries=retry_strategy,
        pool_connections=10,
        pool_maxsize=5,
    )
    session.mount("https://", adapter)
    session.verify = False
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    })
    if PROXIES:
        session.proxies.update(PROXIES)
    return session


def get_oauth_token() -> str | None:
    data = {
        "client_id": "cdse-public",
        "grant_type": "password",
        "username": CDSE_USER,
        "password": CDSE_PASSWORD,
        "scope": "openid",
    }
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    try:
        print("[1/3] 正在获取 CDSE OAuth2 Token ...")
        resp = requests.post(TOKEN_URL, data=data, headers=headers, timeout=30, proxies=PROXIES)
        resp.raise_for_status()
        token = resp.json()["access_token"]
        print("  Token 获取成功")
        return token
    except Exception as e:
        print(f"  Token 获取失败: {str(e)[:200]}")
        return None


def search_products(token: str, wkt: str) -> list:
    """在 CDSE OData 上搜索 SENTINEL-2 L2A 影像"""
    aoi_geo = f"SRID=4326;{wkt}"
    print(f"[2/3] 搜索 AOI (WKT): {aoi_geo}")
    filter_str = (
        f"Collection/Name eq 'SENTINEL-2' "
        f"and OData.CSC.Intersects(area=geography'{aoi_geo}') "
        f"and Attributes/OData.CSC.StringAttribute/any("
        f"att:att/Name eq 'productType' and att/Value eq 'S2MSI2A'"
        f") "
        f"and ContentDate/Start ge '{START_DATE}T00:00:00.000Z' "
        f"and ContentDate/Start le '{END_DATE}T23:59:59.999Z'"
    )
    headers = {"Authorization": f"Bearer {token}"}
    params = {"$filter": filter_str, "$orderby": "ContentDate/Start asc", "$top": 1000}

    try:
        print("  正在请求 CDSE Catalogue ...")
        resp = requests.get(
            f"{CATALOGUE_URL}/Products",
            params=params,
            headers=headers,
            timeout=120,
            proxies=PROXIES,
        )
        resp.raise_for_status()
        products = resp.json().get("value", [])
        print(f"  共匹配到 {len(products)} 景 S2 L2A 影像")
        if products:
            print(f"  示例: {products[0]['Name']}")
        return products
    except Exception as e:
        print(f"  搜索失败: {str(e)[:200]}")
        return []


def parse_roda_path(safe_name: str, resolution_dir: str):
    """解析 SAFE 名称得到 RODA 路径"""
    m = re.search(r"_T(\d{2})([A-Z])([A-Z]{2})_", safe_name)
    if not m:
        return None
    utm, lat_band, grid = m.group(1), m.group(2), m.group(3)
    parts = safe_name.split("_")
    if len(parts) < 3:
        return None
    date_part = parts[2][:8]
    year = date_part[:4]
    month = str(int(date_part[4:6]))
    day = str(int(date_part[6:8]))
    return (
        f"{RODA_BASE_URL}/{RODA_TILES_PREFIX}/{utm}/{lat_band}/{grid}/"
        f"{year}/{month}/{day}/{RODA_AWS_INDEX}/{resolution_dir}/"
    )


def _is_complete_jp2(path: str) -> bool:
    """检查 JP2 文件是否完整"""
    if not os.path.exists(path):
        return False
    if os.path.getsize(path) < MIN_FILE_SIZE:
        return False
    try:
        with open(path, "rb") as f:
            sig = f.read(4)
        if sig in (b"II*\x00", b"MM\x00*", b"\x00\x00\x00\x0c"):
            return True
    except Exception:
        return False
    return False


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
        writer = csv.DictWriter(f, fieldnames=["timestamp", "date_str", "resolution", "error_type", "error_message"])
        if not csv_file_exists:
            writer.writeheader()
        for record in failed_records:
            writer.writerow(record)
    print("[INFO] 失败详情已写入 " + path)


def _download_one_band(session: requests.Session, base_url: str, band: str,
                       save_path: str, referer: str, pbar):
    """下载单个波段（含重试 + 大小校验），进度累加到共享 pbar。返回 (ok, last_err)。"""
    url = f"{base_url}{band}.jp2"
    last_err = ""
    for attempt in range(1, MAX_RETRIES + 1):
        resp = None
        try:
            resp = session.get(url, headers={"Referer": referer},
                               stream=True, timeout=300)
            resp.raise_for_status()
            with open(save_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
            if os.path.getsize(save_path) < MIN_FILE_SIZE:
                raise IOError("file too small")
            return True, ""
        except Exception as e:
            last_err = str(e)[:80]
            if os.path.exists(save_path):
                os.remove(save_path)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * (2 ** (attempt - 1)))
        finally:
            if resp is not None:
                resp.close()
    return False, last_err


def download_scene(session: requests.Session, safe_name: str, bands: list,
                  date_dir: str, resolution_dir: str):
    """下载一景影像的所有波段到指定目录（波段并发）"""
    base_url = parse_roda_path(safe_name, resolution_dir)
    if not base_url:
        print(f"  [SKIP] {safe_name} SAFE 名格式无法解析")
        return False

    safe_dir = os.path.join(date_dir, safe_name)
    os.makedirs(safe_dir, exist_ok=True)

    # 探测路径是否有效（带重试；超时/5xx 不直接放弃，交给后续 GET 再判断）
    test_url = f"{base_url}{bands[0]}.jp2"
    referer = "/".join(test_url.split("/")[:-1]) + "/"
    path_ok = False
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            head = session.head(test_url, headers={"Referer": referer},
                                timeout=60, allow_redirects=True)
            if head.status_code == 404:
                print(f"  [SKIP] {safe_name} 路径无效 (HTTP 404)")
                return False
            if head.status_code < 400:
                path_ok = True
                break
        except Exception:
            pass
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_DELAY * (2 ** (attempt - 1)))
    if not path_ok:
        print(f"  [WARN] {safe_name} 探测超时/失败，仍尝试下载...")

    # 待下载波段（跳过已完整的）
    tasks = []  # (band, save_path)
    for band in bands:
        save_path = os.path.join(safe_dir, f"{band}.jp2")
        if _is_complete_jp2(save_path):
            print(f"  {band}: [SKIP] 已存在")
        else:
            tasks.append((band, save_path))

    if not tasks:
        return True

    # 波段并发下载（共享一个进度条，tqdm.update 线程安全）
    max_workers = min(len(tasks), 4)
    print(f"  并发下载 {len(tasks)} 个波段 (workers={max_workers})...")
    results = {}
    with tqdm(total=None, unit="B", unit_scale=True,
              desc=f"  {safe_name[:24]}", leave=False, ascii=True) as pbar:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            future_to_band = {
                ex.submit(_download_one_band, session, base_url, band, save_path, referer, pbar): band
                for band, save_path in tasks
            }
            for fut in as_completed(future_to_band):
                band = future_to_band[fut]
                try:
                    ok, err = fut.result()
                except Exception as e:
                    ok, err = False, str(e)[:80]
                results[band] = (ok, err)

    failed_bands = []
    for band, _ in tasks:
        ok, err = results.get(band, (False, "no result"))
        if ok:
            print(f"  {band}: [OK]")
        else:
            print(f"  {band}: [FAIL] {err}")
            failed_bands.append(band)

    if failed_bands:
        print(f"  [FAIL] {safe_name} 失败波段: {failed_bands}")
        return False
    return True


# ============================= 处理相关函数 =============================

def merge_single_scene_bands(safe_dir: str, bands: list, merged_dir: str, safe_name: str):
    """合并单景的多个波段"""
    output_path = os.path.join(merged_dir, f"{safe_name}_merged.tif")
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
        return output_path

    band_files = []
    for band in bands:
        matches = list(Path(safe_dir).rglob(f"{band}.jp2"))
        if not matches:
            return None
        band_files.append(str(matches[0]))

    with rasterio.open(band_files[0]) as src:
        profile = src.profile.copy()
        profile.update(count=len(bands), driver='GTiff', dtype=np.uint16, nodata=0)

    with rasterio.open(output_path, 'w', **profile) as dst:
        for i, band_file in enumerate(band_files, 1):
            with rasterio.open(band_file) as src:
                dst.write(src.read(1), i)

    return output_path


def mosaic_multiple_scenes(merged_files: list, date_str: str, mosaic_dir: str):
    """镶嵌同一天的多景影像"""
    output_path = os.path.join(mosaic_dir, f"{date_str}_mosaic.tif")
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
        return output_path

    src_files = [rasterio.open(f) for f in merged_files]
    mosaic_data, out_transform = merge(src_files, bounds=None)

    out_meta = src_files[0].meta.copy()
    out_meta.update(
        driver='GTiff',
        height=mosaic_data.shape[1],
        width=mosaic_data.shape[2],
        transform=out_transform,
        count=mosaic_data.shape[0],
        dtype=np.uint16,
        nodata=0
    )

    with rasterio.open(output_path, 'w', **out_meta) as dst:
        dst.write(mosaic_data)

    for src in src_files:
        src.close()

    return output_path


def crop_to_aoi(src_path: str, date_str: str, crop_dir: str):
    """裁剪到 AOI"""
    output_path = os.path.join(crop_dir, f"{date_str}_cropped.tif")
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
        return output_path

    with rasterio.open(src_path) as src:
        try:
            window = from_bounds(
                BBOX_UTM['left'], BBOX_UTM['bottom'],
                BBOX_UTM['right'], BBOX_UTM['top'],
                src.transform
            ).round_lengths().round_offsets()
        except Exception as e:
            print(f"  [FAIL] 计算裁剪窗口失败: {str(e)}")
            return None

        window = Window(
            max(0, window.col_off), max(0, window.row_off),
            min(window.width, src.width - window.col_off),
            min(window.height, src.height - window.row_off)
        )

        if window.width <= 0 or window.height <= 0:
            print("  [FAIL] 无重叠区域")
            return None

        data = src.read(window=window).astype(np.uint16)
        transform = src.window_transform(window)
        profile = src.profile.copy()
        profile.update(height=window.height, width=window.width, transform=transform)

    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(data)

    return output_path


def convert_to_reflectance_tif(src_path: str, date_str: str, save_dir: str, apply_offset: bool):
    """转成反射率 TIFF（0-1，float32）"""
    output_path = os.path.join(save_dir, f"{date_str}.tif")
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
        return output_path

    with rasterio.open(src_path) as src:
        uint16_data = src.read().astype(np.float32)
        reflectance_data = uint16_data / 10000.0
        if apply_offset:
            reflectance_data = np.maximum(reflectance_data - 0.1, 0.0)
        reflectance_data = np.where(np.isfinite(reflectance_data) & (reflectance_data > 0), reflectance_data, 0.0)

        profile = src.profile.copy()
        profile.update(
            driver='GTiff',
            dtype='float32',
            nodata=0.0,
            compress='deflate',
            zlevel=6,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            crs=TARGET_EPSG
        )

        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(reflectance_data)

    return output_path


# ============================= 主流程 =============================

def process_one_date(date_str: str, safe_names: list, bands: list,
                    save_root: str, resolution_dir: str, temp_base: str):
    """处理单个日期：下载该日期所有景 → 合并 → 镶嵌 → 裁剪 → 转TIFF → 清理"""
    print(f"\n{'=' * 80}")
    print(f"处理日期: {date_str[:4]}-{date_str[4:6]}-{date_str[6:]}")
    print(f"  该日期有 {len(safe_names)} 景影像")
    print(f"{'=' * 80}")

    output_path = os.path.join(save_root, f"{date_str}.tif")
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
        print(f"  [SKIP] {date_str}.tif 已存在")
        return True

    date_dir = os.path.join(temp_base, date_str)
    merged_dir = os.path.join(temp_base, f"{date_str}_merged")
    mosaic_dir = os.path.join(temp_base, f"{date_str}_mosaic")
    crop_dir = os.path.join(temp_base, f"{date_str}_crop")
    os.makedirs(date_dir, exist_ok=True)
    os.makedirs(merged_dir, exist_ok=True)
    os.makedirs(mosaic_dir, exist_ok=True)
    os.makedirs(crop_dir, exist_ok=True)

    session = create_session()

    try:
        # 1. 下载该日期所有景
        merged_files = []
        for safe_name in safe_names:
            print(f"\n  下载: {safe_name}")
            safe_dir = os.path.join(date_dir, safe_name)
            os.makedirs(safe_dir, exist_ok=True)

            if os.path.exists(safe_dir) and len(list(Path(safe_dir).rglob("*.jp2"))) == len(bands):
                print(f"    已下载")
            else:
                ok = download_scene(session, safe_name, bands, date_dir, resolution_dir)
                if not ok:
                    print(f"  [FAIL] 下载失败")
                    return False

            # 2. 合并单景波段
            merged_file = merge_single_scene_bands(safe_dir, bands, merged_dir, safe_name)
            if merged_file:
                merged_files.append(merged_file)

        if not merged_files:
            print("  [FAIL] 没有成功合并的文件")
            return False

        # 3. 镶嵌多景
        mosaic_file = None
        if len(merged_files) == 1:
            mosaic_file = merged_files[0]
        else:
            print(f"\n  镶嵌 {len(merged_files)} 景")
            mosaic_file = mosaic_multiple_scenes(merged_files, date_str, mosaic_dir)

        if not mosaic_file:
            return False

        # 4. 裁剪
        print(f"\n  裁剪到 AOI")
        crop_file = crop_to_aoi(mosaic_file, date_str, crop_dir)
        if not crop_file:
            return False

        # 5. 转反射率 TIFF
        apply_offset = date_str >= S2_OFFSET_DATE
        print(f"\n  转反射率 TIFF (偏移: {'是' if apply_offset else '否'})")
        final_file = convert_to_reflectance_tif(crop_file, date_str, save_root, apply_offset)

        if final_file:
            print(f"\n  ✓ 完成: {final_file}")

            # 6. 清理临时文件
            print(f"\n  清理临时文件")
            try:
                shutil.rmtree(date_dir, ignore_errors=True)
                shutil.rmtree(merged_dir, ignore_errors=True)
                shutil.rmtree(mosaic_dir, ignore_errors=True)
                shutil.rmtree(crop_dir, ignore_errors=True)
            except Exception:
                pass

            gc.collect()
            return True
        else:
            return False

    finally:
        session.close()


def process_one_resolution(bands, save_root, resolution_dir, scenes_by_date, limit=0, failed_records=None):
    """处理单个分辨率（S10或S20）——日期级并发版"""
    if failed_records is None:
        failed_records = []
    temp_base = os.path.join(save_root, "_temp_download")
    os.makedirs(temp_base, exist_ok=True)
    os.makedirs(save_root, exist_ok=True)

    print("=" * 80)
    print(f"处理 {resolution_dir} (波段: {bands})")
    print(f"日期级并发数: {MAX_WORKERS}")
    print("=" * 80)

    date_list = sorted(scenes_by_date.keys())
    print(f"共 {len(date_list)} 天")

    if limit > 0:
        date_list = date_list[:limit]
        print(f"限制只处理前 {limit} 天")

    success_count = 0
    failed_dates = []

    # 第一轮：并发处理所有日期
    with tqdm(total=len(date_list), desc=f"日期进度", unit="天", ascii=True) as pbar:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            future_to_date = {
                ex.submit(process_one_date, date_str, scenes_by_date[date_str],
                          bands, save_root, resolution_dir, temp_base): date_str
                for date_str in date_list
            }
            for fut in as_completed(future_to_date):
                date_str = future_to_date[fut]
                try:
                    ok = fut.result()
                    if ok:
                        success_count += 1
                    else:
                        failed_dates.append(date_str)
                        failed_records.append({
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "date_str": date_str,
                            "resolution": resolution_dir,
                            "error_type": "Download/Processing Failed",
                            "error_message": "Unknown error"
                        })
                except Exception as e:
                    print(f"\n  ✗ 处理 {date_str} 时出错: {e}")
                    failed_dates.append(date_str)
                    failed_records.append({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "date_str": date_str,
                        "resolution": resolution_dir,
                        "error_type": "Exception",
                        "error_message": str(e)[:200]
                    })
                pbar.update(1)

    # 失败重跑（失败多为瞬时超时，再试 2 轮；process_one_date 自带断点续传）
    RETRY_ROUNDS = 2
    for round_idx in range(1, RETRY_ROUNDS + 1):
        if not failed_dates:
            break
        print(f"\n{'=' * 80}")
        print(f"重跑失败日期 第 {round_idx}/{RETRY_ROUNDS} 轮，共 {len(failed_dates)} 天")
        print("=" * 80)
        still_failed = []
        with tqdm(total=len(failed_dates), desc=f"重跑进度", unit="天", ascii=True) as pbar:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                future_to_date = {
                    ex.submit(process_one_date, date_str, scenes_by_date[date_str],
                              bands, save_root, resolution_dir, temp_base): date_str
                    for date_str in failed_dates
                }
                for fut in as_completed(future_to_date):
                    date_str = future_to_date[fut]
                    try:
                        ok = fut.result()
                        if ok:
                            success_count += 1
                            # 成功了，从失败记录里移除之前的错误（如果有）
                            failed_records[:] = [r for r in failed_records if not (r["date_str"] == date_str and r["resolution"] == resolution_dir)]
                        else:
                            still_failed.append(date_str)
                    except Exception as e:
                        print(f"\n  ✗ 重跑 {date_str} 时出错: {e}")
                        still_failed.append(date_str)
                    pbar.update(1)
        failed_dates = still_failed

    # 清理空的临时目录
    try:
        if os.path.exists(temp_base) and not os.listdir(temp_base):
            os.rmdir(temp_base)
    except Exception:
        pass

    print("\n" + "=" * 80)
    print(f"处理 {resolution_dir} 完成!")
    print(f"  成功: {success_count}/{len(date_list)} 天")
    if failed_dates:
        print(f"  失败: {len(failed_dates)} 天")
    print("=" * 80)

    return success_count, failed_dates


def main():
    parser = argparse.ArgumentParser(description="Sentinel-2 L2A 下载工具（按日期处理）")
    parser.add_argument("--res", choices=["10", "20", "all"], default="all",
                        help="分辨率: 10=R10m, 20=R20m, all=两者都下载(默认)")
    parser.add_argument("--limit", type=int, default=0,
                        help="只处理前 N 天 (0 表示全部)")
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
        failed_log_path = os.path.join(S10_DIR, f"failed_S2_{timestamp}.txt")
    if args.failed_csv:
        failed_csv_path = args.failed_csv
    else:
        failed_csv_path = os.path.join(S10_DIR, f"failed_S2_{timestamp}.csv")

    print("=" * 80)
    print("Sentinel-2 L2A 下载工具（按日期处理+多景镶嵌版）")
    print(f"  时间范围: {START_DATE} ~ {END_DATE}")
    print(f"  统一投影: {TARGET_EPSG}")
    print("=" * 80)

    token = get_oauth_token()
    if not token:
        sys.exit(1)

    wkt = utm_to_wgs84_polygon(BBOX_UTM)
    products = search_products(token, wkt)
    if not products:
        print("\n未找到符合条件的影像，退出。")
        sys.exit(0)

    # 按日期分组
    scenes_by_date = defaultdict(list)
    for p in products:
        name = p["Name"]
        m = re.search(r"_(\d{8})T", name)
        if m:
            date_str = m.group(1)
            scenes_by_date[date_str].append(name)

    # 根据参数处理
    all_failed_dates = set()
    all_failed_records = []
    if args.res in ["10", "all"]:
        print(f"\n{'='*80}")
        print(f"开始处理 S10")
        _, failed_dates_10 = process_one_resolution(S10_BANDS, S10_DIR, "R10m", scenes_by_date, args.limit, all_failed_records)
        all_failed_dates.update(failed_dates_10)

    if args.res in ["20", "all"]:
        print(f"\n{'='*80}")
        print(f"开始处理 S20")
        _, failed_dates_20 = process_one_resolution(S20_BANDS, S20_DIR, "R20m", scenes_by_date, args.limit, all_failed_records)
        all_failed_dates.update(failed_dates_20)

    if all_failed_dates:
        write_failed_dates(failed_log_path, sorted(all_failed_dates))
    if all_failed_records:
        write_failed_details_csv(failed_csv_path, all_failed_records)

    print(f"\n{'='*80}")
    print("全部完成!")
    print("=" * 80)


if __name__ == "__main__":
    main()
