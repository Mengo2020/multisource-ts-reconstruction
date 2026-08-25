# -*- coding: utf-8 -*-
"""
step1_download - 统一配置
所有脚本读取同一份配置，方便切换正式区域与测试区域。
"""

import os
import sys
from pathlib import Path
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from project_config import MODE, RAW_DIR  # noqa: E402


# =====================================================================
# 加载本地 .env（敏感信息不入库）。已存在的同名环境变量优先。
# =====================================================================
def _load_dotenv(path: str) -> None:
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


_load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))


# =====================================================================
# 模式选择（在顶层 project_config.py 统一配置，这里从 project_config 导入）
#   - "test" : 九段沙小区域 + 2024-2025，仅用于调试
#   - "prod" : 长江口完整研究区（需在下方"正式生产"区块修改）
# =====================================================================


# =====================================================================
# Copernicus Dataspace Ecosystem (CDSE) 账号
#   注册地址：https://dataspace.copernicus.eu/
#   从同目录 .env 读取（格式见 readme.md「环境变量」），不要写进源码。
# =====================================================================
CDSE_USER = os.environ.get("CDSE_USER", "")
CDSE_PASSWORD = os.environ.get("CDSE_PASSWORD", "")


# =====================================================================
# 测试区域 - 九段沙（utm zone 51N）
#   原始需求：{'left': 402000, 'right': 412000, 'bottom': 3446000, 'top': 3456000}
#   WGS84 经纬度由 pyproj 换算后约为：
#     lon: 121.97 ~ 122.08 ; lat: 31.14 ~ 31.24
# =====================================================================
TEST_BBOX_UTM = {
    "left":   402000,
    "right":  412000,
    "bottom": 3446000,
    "top":    3456000,
}
TEST_START_DATE = "2024-01-01"
TEST_END_DATE   = "2025-12-31"   # 含 2025-12-31


# =====================================================================
# 正式生产区域 - 长江口（utm zone 51N）
#   按需修改 UTM 范围 / 时间范围
# =====================================================================
PROD_BBOX_UTM = {
    "left":   380000,
    "right":  470000,
    "bottom": 3430000,
    "top":    3470000,
}
PROD_START_DATE = "2019-01-01"
PROD_END_DATE   = "2025-12-31"


# =====================================================================
# 根据 MODE 选择实际生效的配置
# =====================================================================
if MODE == "test":
    BBOX_UTM    = TEST_BBOX_UTM
    START_DATE  = TEST_START_DATE
    END_DATE    = TEST_END_DATE
    MAX_WORKERS = 1           # 测试阶段降低并发，避免被封
else:
    BBOX_UTM    = PROD_BBOX_UTM
    START_DATE  = PROD_START_DATE
    END_DATE    = PROD_END_DATE
    MAX_WORKERS = 2

# 数据根由 project_config 按 MODE 派生（test→测试影像 / prod→正式数据）
ROOT_DIR = RAW_DIR

os.makedirs(ROOT_DIR, exist_ok=True)


# =====================================================================
# Sentinel-2 配置
# =====================================================================
S10_DIR = os.path.join(ROOT_DIR, "S10")   # 10m 波段 (B2/B3/B4/B8)
S20_DIR = os.path.join(ROOT_DIR, "S20")   # 20m 波段 (B11/B12/B8A)
S2_MASK_DIR = os.path.join(ROOT_DIR, "S2_mask")  # S2 10m 云掩膜 (来自 GEE)
os.makedirs(S10_DIR, exist_ok=True)
os.makedirs(S20_DIR, exist_ok=True)
os.makedirs(S2_MASK_DIR, exist_ok=True)

S10_BANDS = ["B08", "B04", "B03", "B02"]   # 10m
S20_BANDS = ["B12", "B11", "B8A"]         # 20m

# 云量筛选（用 CDSE 自带的属性 cloudCover，单位 %）
S2_MAX_CLOUD_COVER = 100  # 100 表示下载全部 (不剔任何云量)


# =====================================================================
# GEE 配置（Landsat 8 系列）
# =====================================================================
# GEE 资产根目录（首次运行需 earthengine authenticate）
GEE_FOLDER = "BBB_landsat8"

# 输出子目录
L15_DIR = os.path.join(ROOT_DIR, "L15")             # 15m 全色
L30_DIR = os.path.join(ROOT_DIR, "L30")             # 30m 多光谱
L30_MASK_DIR = os.path.join(ROOT_DIR, "L30_mask")   # 30m 云掩膜
for d in (L15_DIR, L30_DIR, L30_MASK_DIR):
    os.makedirs(d, exist_ok=True)

L8_WRS_PATH = 118
L8_WRS_ROWS = [38, 39]


# =====================================================================
# 网络 / 下载参数
# =====================================================================
MAX_RETRIES = 5
RETRY_DELAY = 3
CHUNK_SIZE  = 8 * 1024 * 1024
MIN_FILE_SIZE = 64 * 1024     # 64KB 以下的 JP2 视为损坏/失败

# RODA 公共下载源
RODA_BASE_URL = "https://roda.sentinel-hub.com"
RODA_TILES_PREFIX = "tiles"
RODA_AWS_INDEX = 0

# CDSE OData 接口
TOKEN_URL     = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CATALOGUE_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1"


# =====================================================================
# 工具函数
# =====================================================================
def utm_to_wgs84_polygon(bbox_utm: dict) -> str:
    """
    把 UTM 框 (EPSG:32651) 转换成 WGS84 WKT 字符串
    供 CDSE OData filter 的 geography'POLYGON(...)' 使用
    注：WKT 标准要求坐标对之间用逗号分隔，否则 OData 解析报 400
    """
    transformer = Transformer.from_crs("EPSG:32651", "EPSG:4326", always_xy=True)
    bl = transformer.transform(bbox_utm["left"],  bbox_utm["bottom"])
    br = transformer.transform(bbox_utm["right"], bbox_utm["bottom"])
    tr = transformer.transform(bbox_utm["right"], bbox_utm["top"])
    tl = transformer.transform(bbox_utm["left"],  bbox_utm["top"])
    # 关闭环，坐标对之间用逗号
    pts = [bl, br, tr, tl, bl]
    coord_str = ",".join(f"{x:.6f} {y:.6f}" for x, y in pts)
    return f"POLYGON(({coord_str}))"


def utm_to_wgs84_bbox_dict(bbox_utm: dict) -> dict:
    """
    把 UTM 框 (EPSG:32651) 转换成 WGS84 (lon_min, lon_max, lat_min, lat_max)
    供 GEE ee.Geometry.Rectangle 使用
    """
    transformer = Transformer.from_crs("EPSG:32651", "EPSG:4326", always_xy=True)
    bl = transformer.transform(bbox_utm["left"],  bbox_utm["bottom"])
    tr = transformer.transform(bbox_utm["right"], bbox_utm["top"])
    return {
        "lon_min": bl[0],
        "lon_max": tr[0],
        "lat_min": bl[1],
        "lat_max": tr[1],
    }


if __name__ == "__main__":
    print(f"MODE         = {MODE}")
    print(f"BBOX_UTM     = {BBOX_UTM}")
    print(f"TIME RANGE   = {START_DATE}  ~  {END_DATE}")
    print(f"ROOT_DIR     = {ROOT_DIR}")
    print(f"WGS84 WKT    = {utm_to_wgs84_polygon(BBOX_UTM)}")
