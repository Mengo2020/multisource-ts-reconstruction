# 多源遥感时间序列重建流水线

融合 **Sentinel-2** 与 **Landsat 8/9**，自动构建 **10 m 分辨率、逐日、无云**的地表反射率时间序列。全流程从数据下载、预处理、时空融合、中间处理到时间序列重建，均可一键运行。

## 背景与目标

长江口是典型的河口海岸带，滩面随潮汐周期性地淹退，地表反射率变化剧烈，且研究区云量常年偏高；刻画这类地表，需要观测同时具备较高的空间分辨率与时间密度，而单一卫星很难两者兼顾：

- **Sentinel-2**：10 m 分辨率、重访周期短，时间密度好；但常被云遮挡，可用无云观测大量缺测。
- **Landsat 8/9**：辐射质量稳定、波段设计成熟；但 30 m 分辨率与较长的重访周期，难以跟上滩面的反复淹退。

本项目把两者的优势合二为一：通过时空融合与时间序列建模，填补缺测与云霾，构建长江口连续、无云、逐日的 10 m 地表反射率时间序列，为潮滩淹没频率、土地利用/覆盖变化等分析提供数据基础。流程本身与具体研究区解耦，**可为一般场景的地表反射率时间序列数据产品研制提供参考**——更换研究区与数据源即可复用。

## 处理流程

流水线分五步，前一步的输出即后一步的输入：

1. **下载**：经 CDSE 与 GEE 批量下载 Sentinel-2 影像、Landsat 8/9 影像及其云掩膜。
2. **预处理**：统一 ROI 裁剪、光学质量清洗、云掩膜融合与扩张，并将全部影像对齐到 UTM 51N 网格。
3. **时空融合**：先由 net1 完成 Sentinel-2 自融合（S10+S20 → 六波段），再由 net2 将 Landsat 超分并与 Sentinel-2 对齐成 10 m 六波段影像。
4. **中间处理**：将 Landsat 配准到 Sentinel-2 基准面、去除残云，逐日合并为时间序列。
5. **时间序列重建**：写入 Zarr，逐像元谐波建模重建无云逐日影像，潮间带像元引入潮高约束，并可导出 GeoTIFF。

```
step1_download → step2_preprocess → step3_fusion → step4_intermediate → step5_reconstruct
  原始下载          裁剪/清洗/掩膜        时空融合       配准/去云/合并       zarr/谐波重建
```

## 方法简述

- **双源时空融合**：net1 以 Sentinel-2 自身观测重建同源时间序列；net2 基于扩散（diffusion）超分辨网络，把 Landsat 升尺度并融合到与 Sentinel-2 对齐的 10 m 网格，统一输出 SWIR2、SWIR1、近红外、红、绿、蓝六个波段。
- **谐波 / 稳健回归重建**：对每个像元的每个波段独立拟合以年周期为基线的谐波模型，用传感器加权与稳健估计（Huber＋Ridge）抑制云的干扰，兼顾预测精度与数值稳定。
- **潮位约束**：潮间带像元的模型引入 TMD 潮汐模型的逐时潮高，使重建结果更贴合滩面的淹退过程。
- **薄云移除与观测不规则对抗**：先按 Sun et al.（2024）将薄云观测置为无效；再以 `irregularity = 标准差(观测间隔)/均值(观测间隔)` 衡量观测分布，自适应地在保精度的近似最小二乘与抗过拟合的稳健回归之间切换，避免观测稀疏或不规则造成的伪厚云。

可执行路径、逐年独立的中间产物等更细的方法说明，见各步骤的 `readme.md`。

## 目录结构

```
├── project_config.py        # 项目总配置：数据根 / MODE / 各步目录链
├── cleanup.py               # 中间文件清理（--stage N / all / --yes）
├── requirements.txt         # Python 依赖
├── step1_download/          # 数据下载（CDSE + GEE）
├── step2_preprocess/        # 数据预处理
├── step3_fusion/            # 时空融合（net1 / net2）
├── step4_intermediate/      # 中间处理（配准 / 去云 / 合并）
└── step5_reconstruct/       # 时间序列重建
```

## 环境要求与安装

- Python 3.10+
- 安装依赖：

```bash
pip install -r requirements.txt
```

若已有 `pytorch` conda 环境（本项目开发环境 `D:\anaconda3\envs\pytorch`），直接在其中执行即可。

## 快速开始

**1. 账号与认证**

- GEE（用于下载 Landsat 与 S2 云掩膜）：一次性认证

```bash
python -m earthengine authenticate
```

- CDSE（用于下载 Sentinel-2）：注册 https://dataspace.copernicus.eu/ 后，创建 `step1_download/.env`（已被 `.gitignore` 排除，勿提交）：

```
CDSE_USER=你的 CDSE 邮箱
CDSE_PASSWORD=你的 CDSE 密码
```

**2. 配置数据根与运行区域**

数据根默认在 `<项目根>\data`（随项目整体迁徙）。若数据已在其他磁盘，可用环境变量指向而不搬动：

```bash
setx BBB_DATA_ROOT F:\大论文_自动化运行
```

区域在 `project_config.py` 中切换：

```python
MODE = "test"   # "test"=九段沙小区域（2024-2025）/"prod"=长江口完整区
```

**3. 逐步运行**

```bash
cd step1_download && python run.py     # 下载
cd step2_preprocess && python run.py   # 预处理
cd step3_fusion      && python run.py   # 时空融合
cd step4_intermediate && python run.py  # 中间处理
cd step5_reconstruct && python run.py   # 时间序列重建
```

每一步都可独立重跑，中途出错无需重头开始；也可进入 step 下的子目录逐个小脚本执行。

## 配置说明

| 变量 | 说明 |
|------|------|
| `DATA_ROOT` | 数据根目录（默认 `<项目根>\data`，可用环境变量 `BBB_DATA_ROOT` 覆盖） |
| `MODE` | `"test"`（九段沙小区域） / `"prod"`（长江口完整区） |
| `TARGET_EPSG` | 统一投影（默认 UTM Zone 51N） |
| `RAW_DIR` … `RECONSTRUCT_DIR` | 各步输入 / 输出目录链（随 test/prod 自动派生） |

各步 `config.py` 从 `project_config` 导入共享路径，不再各自硬编码。测试 / 正式区域的 BBOX 与时间窗在 `step1_download/config.py` 的 `TEST_*` / `PROD_*` 区块配置。

## 中间文件清理

流水线每完成一步，其上游原始 / 中间产物即被后续产物取代，可安全删除以释放磁盘：

```bash
python cleanup.py                     # 预览全流程可删文件（dry-run）
python cleanup.py --stage 3 --yes     # 真正删除 step3 完成后可删的中间物
```

真正需要长期保留的最终产物只有两处：`中间处理\TS`（逐日时间序列）与 `时间序列重建\results`（重建结果）。

## 说明

- 推理所需的模型权重已随仓库上传：`net1/checkpoint/net1_v1/model_300.pth`（net1）与 `net2/config/unet_AD_best/I915200_E740_gen.pth`（net2，`sr_diffusion_infer_x4.json` 的 `resume_state` 已指向该路径）；训练优化器检查点 `net2/config/unet_AD_best/I915200_E740_opt.pth`（约 176 MB）因超出 GitHub 单文件 100 MB 上限未上传，如需完整训练产物请单独获取。
- 数据默认位于 `<项目根>\data`（可用 `BBB_DATA_ROOT` 指向其他位置），不入仓库。
- `step5_reconstruct/01_write_data/get_tide_height.m` 为 MATLAB 脚本，需先运行生成 `tide_height_grid.csv`，之后 `04_write_tide.py` 才能写入潮高（潮间带像元重建会用到潮位）。

## 应用的方法与论文

| 环节 | 方法 / 数据产品 | 主要依据 |
|------|------------------|----------|
| 数据下载平台 | 经 GEE 批量下载 Landsat 8/9 与云掩膜、CDSE 下载 Sentinel-2 | Gorelick et al.（2017） |
| Sentinel-2 影像 | 地表反射率（`COPERNICUS/S2_SR_HARMONIZED`） | Drusch et al.（2012） |
| Landsat 8/9 影像 | Collection 2 地表反射率 | Wulder et al.（2019） |
| Landsat 云掩膜 | CFMask `QA_PIXEL`（云/云影/雪） | Zhu & Woodcock（2012）；Zhu et al.（2015） |
| Sentinel-2 云掩膜 | Cloud Score+（`cs` 云概率，GEE `CLOUD_SCORE_PLUS`） | Pasquarella et al.（2023） |
| 地理配准 | AROSICS 亚像元配准 | Scheffler et al.（2017） |
| 传感器差异校正 | S2A/L8 BRDF 反射率与 NDVI 差异校正 | Zhang et al.（2018） |
| 时空融合 net1 | Sentinel-2 自身同源重建 | Wu et al.（2022） |
| 跨源超分 net2 | Landsat→10 m 超分融合（扩散模型 diffusion） | Saharia et al.（2022） |
| 薄云移除 | 像素邻域薄云掩膜扩张，观测置为 NODATA | Sun et al.（2024） |
| 重建控制器 | 观测不规则触发器（自适应稳健估计） | Zhang et al.（2021） |
| 潮位建模 | 逐时潮高输入 | Padman & Erofeeva（2005） |


**参考论文：**

1. Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment*, 202, 18–27.
2. Drusch, M., Del Bello, U., Carlier, S., Colin, O., Fernandez, V., Gascon, F., Hoersch, B., Isola, C., Laberinti, P., Martimort, P., Meygret, A., Spoto, F., Sy, O., Marchese, F., & Bargellini, P. (2012). Sentinel-2: ESA's optical high-resolution mission for GMES operational services. *Remote Sensing of Environment*, 120, 25–36.
3. Wulder, M. A., Loveland, T. R., Roy, D. P., Crawford, C. J., Masek, J. G., Woodcock, C. E., Allen, R. G., Anderson, M. C., Belward, A. S., Cohen, W. B., et al. (2019). Current status of Landsat program, science, and applications. *Remote Sensing of Environment*, 225, 127–147.
4. Zhu, Z., & Woodcock, C. E. (2012). Object-based cloud and cloud shadow detection in Landsat imagery. *Remote Sensing of Environment*, 118, 83–94.
5. Zhu, Z., Wang, S., & Woodcock, C. E. (2015). Improvement and expansion of the Fmask algorithm: cloud, cloud shadow, and snow detection for Landsats 4–7, 8, and Sentinel 2 images. *Remote Sensing of Environment*, 159, 269–277.
6. Pasquarella, V. J., Brown, C. F., Czerwinski, W., & Rucklidge, W. J. (2023). Comprehensive quality assessment of optical satellite imagery using weakly supervised video learning. *2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, 2124–2134. doi:10.1109/CVPRW59228.2023.00206.
7. Scheffler, D., Hollstein, A., Diedrich, H., Segl, K., & Hostert, P. (2017). AROSICS: An automated and robust open-source image co-registration software for multi-sensor satellite data. *Remote Sensing*, 9(7), 676. doi:10.3390/rs9070676.
8. Zhang, H. K., Roy, D. P., Yan, L., Li, Z., Huang, H., Vermote, E., Skakun, S., & Roger, J.-C. (2018). Characterization of Sentinel-2A and Landsat-8 top of atmosphere, surface, and nadir BRDF adjusted reflectance and NDVI differences. *Remote Sensing of Environment*, 215, 482–494. doi:10.1016/j.rse.2018.04.031.
9. Wu, J., Lin, L., Li, T., Cheng, Q., Zhang, C., & Shen, H. (2022). Fusing Landsat 8 and Sentinel-2 data for 10-m dense time-series imagery using a degradation-term constrained deep network. *International Journal of Applied Earth Observation and Geoinformation*, 108, 102738.
10. Saharia, C., Ho, J., Chan, W., Salimans, T., Fleet, D. J., & Norouzi, M. (2022). Image super-resolution via iterative refinement. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 45(4), 4713–4726.
11. Sun, C., Li, J., Liu, Y., Pan, T., Shi, K., & Cai, X. (2024). Synthesizing Landsat images using time series model-fitting methods for China's coastal areas against sparse and irregular observations. *GIScience & Remote Sensing*, 61(1), 2421574. doi:10.1080/15481603.2024.2421574.
12. Zhang, J., Shang, R., Rittenhouse, C., Witharana, C., & Zhu, Z. (2021). Evaluating the impacts of models, data density and irregularity on reconstructing and forecasting dense Landsat time series. *Science of Remote Sensing*, 4, 100023. doi:10.1016/j.srs.2021.100023.
13. Padman, L., & Erofeeva, S. Y. (2005). *Tide Model Driver (TMD) Manual*. Technical Report, Earth & Space Research, Seattle, WA.