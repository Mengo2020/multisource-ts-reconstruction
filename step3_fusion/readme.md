# step3_fusion · 时空融合

## 1. 处理流程

### 核心概念

- **net1**: Sentinel-2 自融合（S10 + S20 → 6 波段融合结果）
- **net2**: Landsat-Sentinel 超分融合（sr + AD + PAN → 10 m 6 波段 L10）

### 流水线使用
1. 对 `S10\S20` 完成 net1 融合，输出到 `时空融合\S10`
2. `时空融合\S10 + S2_mask` 采用季度中值合成，得到 `时空融合\AD`
3. 对 `L30`（B7/6/5/4/3/2）、`L15`（B8）重采样到 10 m，得到 `时空融合\sr` 与 `时空融合\PAN`
4. net2 输入：`sr + AD + PAN`，输出 10 m 6 波段，波段顺序（B7/6/5/4/3/2）

一键运行：`python run.py`（依次 net1 → net2）。


## 2. net1 输入输出

### 输入

- **S10**: Sentinel-2 10m分辨率，4波段（B08,B04,B03,B02）
- **S20**: Sentinel-2 20m分辨率，3波段（B12,B11,B8A）

### 输出

- **结果**: 6波段融合影像，输出到 `<DATA_ROOT>\时空融合\S10`
  - 波段顺序：（B12,B11,B08A,B4,B3,B2）

## 配置说明

`config.py` 从顶层 [project_config.py](../project_config.py) 导入共享路径：

```python
# 输入路径（step2_preprocess 的输出）
INPUT_BASE = PREPROCESS_DIR   # <DATA_ROOT>\预处理影像

# 输出路径
OUTPUT_BASE = FUSION_DIR      # <DATA_ROOT>\时空融合
```

切换测试 / 正式区域只需修改 [project_config.py](../project_config.py) 顶部的 `MODE`。

## 处理逻辑细节

### net1处理逻辑

1. 读取S10（4通道）和S20（3通道）
2. 将图像分割为300×300的补丁
3. 批量输入net1模型推理
4. 合并补丁为完整图像
5. 拼接HR原始数据与模型输出
6. 保存结果

