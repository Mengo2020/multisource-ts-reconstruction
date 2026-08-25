# step1_download · 数据下载

从 Sentinel-2（CDSE）与 Landsat 8/9（GEE）下载长江口研究区影像与云掩膜。

## 数据集一览

| 代号 | 卫星 | 分辨率 | 说明 |
|------|------|--------|------|
| S10 | Sentinel-2 | 10 m | B08/B04/B03/B02 |
| S20 | Sentinel-2 | 20 m | B12/B11/B8A |
| S2_mask | Sentinel-2 | 10 m | 云掩膜 |
| L15 | Landsat 8 | 15 m | 全色 B8 |
| L30 | Landsat 8 | 30 m | B7/B6/B5/B4/B3/B2 |
| L30_mask | Landsat 8 | 30 m | 云掩膜 |

## 核心约定

### 掩膜 (Mask) 统一约定
- **0** = 无效像素（云、云影、饱和、填充、无数据）
- **1** = 有效像素

### 坐标系统
- 统一为 **EPSG:32651** (UTM Zone 51N)

### 区域切换 (顶层 project_config.py)
- `MODE = "test"` - 九段沙 10×10 km, 2024-2025
- `MODE = "prod"` - 长江口完整研究区

## 环境变量

敏感信息不再写入源码，改从同目录 `.env` 读取（`config.py` 导入时自动加载）：

```
# step1_download/.env
CDSE_USER=你的 CDSE 邮箱
CDSE_PASSWORD=你的 CDSE 密码
```

`.env` 已加入 `.gitignore`，不会被提交。若已用 `setx` 设置过同名环境变量，则优先使用环境变量。

## 使用方法

### 一键运行
```bash
python run.py    # 依次：下载S2 → 下载S2_mask → 下载L89 → 下载L89_mask
```

### 基础用法（逐个脚本，便于分步/重跑）
```bash
# S2 10m/20m
USE_PROXY=1 python download_s2.py --res 10
USE_PROXY=1 python download_s2.py --res 20

# S2 云掩膜
python download_s2_mask.py

# L8/9 (L15/L30)
python download_l89.py

# L8/9 云掩膜 (独立)
python download_l89_mask.py
```

### 失败记录与重跑
```bash
# 自动保存失败记录（默认文件名带时间戳）
python download_s2.py --res all

# 手动指定失败记录文件
python download_s2.py --res all --failed-log my_failures.txt --failed-csv my_failures.csv

# 只重跑之前失败的日期
python download_s2.py --retry-failed my_failures.txt
python download_s2_mask.py --retry-failed my_failures.txt
python download_l89.py --retry-failed my_failures.txt
python download_l89_mask.py --retry-failed my_failures.txt
```

### 功能说明
- **失败自动重跑**：所有脚本都会在第一轮处理完成后，自动重跑 2 轮失败日期
- **日期级并发**：S2 由 `config.MAX_WORKERS` 控制（test=1 / prod=2），GEE 脚本固定 2
- **进度显示**：tqdm 进度条实时显示下载进度
- **失败记录格式**：
  - **TXT**：仅日期列表，方便重跑
  - **CSV**：包含时间戳、日期、错误类型、错误详情，方便排查

## GEE 认证与下载

### GCP 项目
- 项目 ID：`ee-caiaer810`（GEE 脚本默认值，可用环境变量 `EE_PROJECT_ID` 覆盖）
- 首次运行需一次性授权：`python -m earthengine authenticate`

### Service Account（无人值守推荐）
服务器 / CI / 长周期重跑时可改用 Service Account，避免每次浏览器授权：

1. 在 GCP 控制台创建服务账号，角色给 `Earth Engine Resource Viewer`
2. 下载 JSON 密钥到本地
3. 在 https://code.earthengine.google.com/ 的 Settings → Service accounts → Accept list 添加该账号邮箱
4. 将脚本中 `_ee_initialize()` 替换为 `ee.ServiceAccountCredentials(...)` 初始化

### 下载策略
| 策略 | 命令参数 | 适用场景 |
|------|---------|---------|
| getDownloadURL | `--strategy direct`（默认） | 小 AOI，单景 ≤ 32 MB，无 Drive 中转 |
| Export.toAsset | `--strategy asset` | 大 AOI / 长期 / 可复用中间结果（GEE Asset 250 GB 免费） |

### 切到正式生产（长江口）
1. 顶层 [project_config.py](../project_config.py) 顶部 `MODE = "prod"`
2. 调整本目录 [config.py](config.py) 的 `PROD_BBOX_UTM` / `PROD_START_DATE` / `PROD_END_DATE`
3. L8/9 用 `python download_l89.py --strategy asset`（避开 getDownloadURL 32 MB 限制）
4. S2 将 `MAX_WORKERS` 从 1 调到 2-4

### 排错速查
| 现象 | 原因 / 修法 |
|------|------------|
| `EEException: Project ... not found` | 当前登录账号不是 `ee-caiaer810` 成员，去 GCP IAM 添加 |
| `Image.select: Band pattern 'B8' did not match` | L8 的 B8 在 TOA 集合里，代码已用 `l8_toa_collection_for_date` 处理 |
| getDownloadURL 返回 ZIP | 正常行为，脚本自动解包 |
| 503/429 from `catalogue.dataspace.copernicus.eu` | 限速，脚本自动重试 5 次；或 `MAX_WORKERS=1` 降低并发 |

## 注意事项
S2 下载逻辑适配大区域影像，选定小区域下载较慢。
