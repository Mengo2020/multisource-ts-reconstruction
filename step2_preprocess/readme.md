# step2_preprocess · 数据预处理

## 目录结构
```
step2_preprocess/
├── config.py              # 统一配置（共享路径来自顶层 project_config.py）
├── run.py                 # 一键处理（ROI → mask → 光学）
├── utils.py               # 工具函数
├── 00_calculate_roi.py    # 自动计算统一ROI
├── 01_process_masks.py    # 处理云掩膜
└── 02_process_optical.py  # 处理光学影像
```

---

## 核心约定

### 掩膜约定
```
0 = 无效（云、nodata、饱和、填充等）
1 = 有效
```

### 反射率范围
```
0 ≤ 反射率 ≤ 1
```

### nodata约定
```
数值 0 = nodata
```

---

## 完整处理流程

> **一键运行**：`python run.py`（依次 00 计算 ROI → 01 处理掩膜 → 02 处理光学）。
> 以下为分步说明。

### 第一步：自动计算统一ROI（⭐ 重要！推荐先运行）
```powershell
cd e:\BBBliucheng\step2_preprocess
python 00_calculate_roi.py
```

**目的**：先解决大空间范围差异，再解决边界对齐问题，确保所有影像在空间范围完全一致，且像素网格严格对齐

这个脚本会：
1. 扫描所有影像目录（S10、S20、L30、L15、各mask）
2. 读取第一张影像的空间范围
3. 计算所有影像的交集作为统一ROI
   - Left: 取最大值（最靠右）
   - Right: 取最小值（最靠左）
   - Bottom: 取最大值（最靠上）
   - Top: 取最小值（最靠下）
4. **以L30为基准，每个边界分别试0m和30m两个位置**（关键！）
   - Left/Bottom（取大值）: L30基准 + offset (0和+30)
   - Right/Top（取小值）: L30基准 + offset (0和-30)
   - 对齐条件：影像边界 - ROI边界 是5m的倍数
   - 因为10,15,20,30最小公倍数是60，试2次一定能找到对齐位置
5. 自动更新config.py中的ROI_BBOX_UTM


---

### 第二步：处理云掩膜
```powershell
python 01_process_masks.py
```

处理内容：
1. **直接从01数据下载的原始影像读取**
2. 剪裁原始云掩膜到ROI
3. 从原始光学影像生成nodata掩膜（检测所有波段：任意波段是nodata，该像素就无效）
4. **融合逻辑**（云掩膜是基础，nodata是补充）：
   ```python
   final_mask = cloud_mask.copy()
   final_mask[云有效但nodata无效的区域] = 0
   ```
5. 掩膜扩张（可选，config.py配置）
6. 保存（用原始光学影像做参考，保证范围、投影完全一致）

处理数据：
- S2_mask
- L30_mask

---

### 第三步：处理光学影像
```powershell
python 02_process_optical.py
```

处理内容：
1. **直接从01数据下载的原始影像读取**
2. 剪裁到统一ROI范围
3. 清理异常值（限制在 [0, 1]，nodata/NaN设为0）
4. Sentinel-2偏移修正（2022-01-25之后的影像减0.1） 
5. 保存为float32 GeoTIFF（可选，通过save_result控制）

处理数据：
- S10（10m）
- S20（20m）
- L30（30m）

---

## 输出保证

✅ **空间范围一致**：所有影像使用统一ROI裁剪
✅ **像素网格对齐**：以S10（10m）为基准，所有分辨率像素严格对齐
✅ **数值范围正确**：反射率在0-1之间，无异常值
✅ **投影统一**：EPSG:32651
✅ **掩膜一致**：云掩膜和光学影像严格对齐

- **光学影像**：`<DATA_ROOT>\预处理影像\S10\`、`S20\`、`L30\`
- **云掩膜**：`<DATA_ROOT>\预处理影像\S2_mask\`、`L30_mask\`
- 文件名格式：`YYYYMMDD.tif`
- 每张光学影像对应一张云掩膜，按日期匹配

---

## 配置修改

在 `config.py` 中可以修改：
- ROI范围：`ROI_BBOX_UTM`
- 云掩膜扩张大小：`MASK_DILATION_PIXELS`
- 输入输出路径
- 反射率范围


---

## 新流程的核心改进

1. **先处理mask，再处理光学**：建立完整的mask库，后续处理更稳妥
2. **直接基于原始影像处理**：不再依赖预处理后的中间文件，减少IO和磁盘占用
3. **utils.py增强**：新增`load_raw_and_process`函数，支持从原始影像直接处理
4. **向后兼容**：保留原有的`clip_to_roi`等函数，仍然可以按旧流程使用
