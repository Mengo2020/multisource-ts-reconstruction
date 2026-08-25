import os
import sys
import time
import warnings
import argparse
import math
import numpy as np
import glob
import re
import torch
from functools import partial
from osgeo import gdal
from torch.utils.data import Dataset
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from project_config import PREPROCESS_DIR, FUSION_DIR  # noqa: E402

warnings.filterwarnings("ignore")


# --------------- 数据处理工具函数 ---------------

def pymat2mat(mat_py):
    """将C×H×W格式的张量转换为H×W×C格式的numpy数组"""
    return mat_py.transpose(1, 2, 0)


def mat2pymat(mat):
    """将H×W×C格式的numpy数组转换为C×H×W格式的张量"""
    return mat.transpose(2, 0, 1)


def ImgDivide(img, patch_size_hei, patch_size_wid, overlap=0):
    """
    将图像分割成多个重叠的300×300小块，处理边缘情况
    img: 输入图像 [C, H, W]
    patch_size_hei, patch_size_wid: 块大小（默认300×300）
    overlap: 块之间的重叠像素数
    """
    C, H, W = img.shape

    step_hei = patch_size_hei - overlap
    step_wid = patch_size_wid - overlap

    # 确保边缘块能完整覆盖图像（不足300时自动调整起始坐标）
    n_hei = max(1, math.ceil((H - patch_size_hei) / step_hei) + 1)
    n_wid = max(1, math.ceil((W - patch_size_wid) / step_wid) + 1)

    patches = []
    coords = []

    for i in range(n_hei):
        for j in range(n_wid):
            h_start = min(i * step_hei, H - patch_size_hei)
            w_start = min(j * step_wid, W - patch_size_wid)

            # 提取300×300补丁（边缘块自动适配）
            patch = img[:, h_start:h_start + patch_size_hei, w_start:w_start + patch_size_wid]
            patches.append(patch)
            coords.append((h_start, w_start, patch_size_hei, patch_size_wid))

    return np.array(patches), coords


def ImgMerge(patches, coords, output_shape, overlap=0, blend_type='avg'):
    """
    将300×300补丁合并成完整图像，处理重叠区域
    patches: 块列表 [N, C, 300, 300]
    coords: 每个块在原图中的坐标列表
    output_shape: 输出图像形状 [C, H, W]
    overlap: 块之间的重叠像素数
    blend_type: 重叠区域融合方式，'avg'或'max'
    """
    C, H, W = output_shape
    result = np.zeros(output_shape, dtype=np.float32)
    count = np.zeros((H, W), dtype=np.int32)

    for patch, (h_start, w_start, patch_h, patch_w) in zip(patches, coords):
        # 处理边缘补丁可能超出原图的情况
        h_end = min(h_start + patch_h, H)
        w_end = min(w_start + patch_w, W)
        patch_h_valid = h_end - h_start
        patch_w_valid = w_end - w_start

        if blend_type == 'avg':
            result[:, h_start:h_end, w_start:w_end] += patch[:, :patch_h_valid, :patch_w_valid]
            count[h_start:h_end, w_start:w_end] += 1
        elif blend_type == 'max':
            patch_region = patch[:, :patch_h_valid, :patch_w_valid]
            result_region = result[:, h_start:h_end, w_start:w_end]
            result[:, h_start:h_end, w_start:w_end] = np.maximum(result_region, patch_region)

    # 重叠区域取平均，避免拼接痕迹
    if blend_type == 'avg':
        valid_mask = count > 0
        result[:, valid_mask] /= count[valid_mask]

    return result


def readtiff(fileName):
    """读取TIFF文件，返回地理信息和图像数据"""
    dataset = gdal.Open(fileName)
    if dataset is None:
        raise FileNotFoundError(f"无法打开文件: {fileName}")

    im_width = dataset.RasterXSize
    im_height = dataset.RasterYSize
    im_geotrans = dataset.GetGeoTransform()
    im_proj = dataset.GetProjection()
    im_data = dataset.ReadAsArray()

    return im_geotrans, im_proj, im_width, im_height, im_data


def writetiff(im_data, im_geotrans, im_proj, path):
    """
    写入TIFF文件
    im_data: 图像数据，格式为 [H, W, C] 或 [C, H, W]
    """
    if len(im_data.shape) == 3:
        if im_data.shape[0] in [1, 3, 4]:
            C, H, W = im_data.shape
        else:
            H, W, C = im_data.shape
            im_data = im_data.transpose(2, 0, 1)
    elif len(im_data.shape) == 2:
        H, W = im_data.shape
        C = 1
        im_data = im_data.reshape(1, H, W)
    else:
        raise ValueError(f"不支持的图像数据维度: {im_data.shape}")

    if 'int8' in im_data.dtype.name:
        datatype = gdal.GDT_Byte
    elif 'int16' in im_data.dtype.name:
        datatype = gdal.GDT_UInt16
    else:
        datatype = gdal.GDT_Float32

    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(path, W, H, C, datatype)

    dataset.SetGeoTransform(im_geotrans)
    dataset.SetProjection(im_proj)

    for i in range(C):
        dataset.GetRasterBand(i + 1).WriteArray(im_data[i])

    dataset = None


# --------------- 数据集类 ---------------

class NET1Dataset(Dataset):
    def __init__(self, s2_data1, s2_data2):
        """
        初始化NET1数据集
        s2_data1: Sentinel-2高分辨率300×300补丁 [N, C, 300, 300]
        s2_data2: Sentinel-2低分辨率对应补丁 [N, C, 150, 150]
        """
        super().__init__()
        self.s2_data1 = torch.from_numpy(s2_data1).float()
        self.s2_data2 = torch.from_numpy(s2_data2).float()

    def __getitem__(self, index):
        return self.s2_data1[index], self.s2_data2[index]

    def __len__(self):
        return len(self.s2_data1)


# --------------- 辅助函数 ---------------

def find_checkpoint(savedir):
    """查找最新的检查点文件"""
    file_list = glob.glob(os.path.join(savedir, 'model_*.pth'))
    if not file_list:
        return 0

    epochs_exist = []
    for m in file_list:
        result = re.findall(".*model_(.*).pth.*", m)
        if result:
            epochs_exist.append(int(result[0]))

    return max(epochs_exist) if epochs_exist else 0


def extract_date_from_filename(filename: str) -> str:
    """从文件名提取YYYYMMDD日期字符串"""
    match = re.search(r'(\d{8})', filename)
    return match.group(1) if match else ""


def get_tiff_files(folder_path, file_suffix='.tif'):
    """获取文件夹内所有指定后缀的TIFF文件，按文件名排序"""
    if not os.path.isdir(folder_path):
        raise NotADirectoryError(f"路径不是文件夹: {folder_path}")

    tiff_files = glob.glob(os.path.join(folder_path, f'*{file_suffix}'))
    tiff_files.sort()  # 确保HR和LR文件一一对应

    if not tiff_files:
        raise FileNotFoundError(f"文件夹 {folder_path} 中未找到 {file_suffix} 文件")

    return tiff_files


def get_matched_file_pairs(hr_dir: str, lr_dir: str, file_suffix='.tif') -> list:
    """
    按日期匹配HR和LR文件对

    返回: [(hr_file, lr_file, date_str), ...] 按日期排序
    """
    # 获取文件列表
    hr_files = glob.glob(os.path.join(hr_dir, f'*{file_suffix}'))
    lr_files = glob.glob(os.path.join(lr_dir, f'*{file_suffix}'))

    # 按日期构建字典
    hr_dict = {}
    for f in hr_files:
        date_str = extract_date_from_filename(os.path.basename(f))
        if date_str:
            hr_dict[date_str] = f

    lr_dict = {}
    for f in lr_files:
        date_str = extract_date_from_filename(os.path.basename(f))
        if date_str:
            lr_dict[date_str] = f

    # 按日期匹配
    common_dates = sorted(set(hr_dict.keys()) & set(lr_dict.keys()))

    matched_pairs = []
    for date_str in common_dates:
        matched_pairs.append((hr_dict[date_str], lr_dict[date_str], date_str))

    return matched_pairs


# --------------- 主程序 ---------------

def main():
    parser = argparse.ArgumentParser(description='NET1 - 300×300块批量处理卫星图像')
    parser.add_argument('--model', default=os.path.join('./checkpoint', 'net1_v1'), type=str, help='模型路径')
    parser.add_argument('--nFeat', type=int, default=64, help='特征图数量')
    parser.add_argument('--nDense', type=int, default=6, help='RDB中的密集层数')
    parser.add_argument('--ncha_s2_hr', type=int, default=4, help='高分辨率通道数')
    parser.add_argument('--ncha_s2_lr', type=int, default=3, help='低分辨率通道数')
    parser.add_argument('--batch_size', default=64, type=int, help='批量大小')
    parser.add_argument('--epoch', default=50, type=int, help='训练轮数')
    parser.add_argument('--lr', default=1e-3, type=float, help='学习率')
    parser.add_argument('--growthRate', type=int, default=32, help='密集网络的增长率')
    parser.add_argument('--gpu', default='0', type=str, help='GPU ID')
    parser.add_argument('--device', default=0, type=int, help='设备选择，-1为CPU，0为GPU')
    parser.add_argument('--s2_hr_data_dir', default=str(PREPROCESS_DIR / "S10"), type=str,
                        help='高分辨率图像文件夹路径')
    parser.add_argument('--s2_lr_data_dir', default=str(PREPROCESS_DIR / "S20"), type=str,
                        help='低分辨率图像文件夹路径')
    parser.add_argument('--net1_result_dir', default=str(FUSION_DIR / "S10"), type=str, help='结果输出文件夹路径')
    parser.add_argument('--patch_size_hr', default=300, type=int, help='高分辨率补丁大小（默认300）')
    parser.add_argument('--patch_size_lr', default=150, type=int, help='低分辨率补丁大小（默认150）')
    parser.add_argument('--block_overlap', default=0, type=int, help='块之间的重叠像素数')
    parser.add_argument('--file_suffix', default='.tif', type=str, help='待处理文件后缀（默认.tif）')

    args = parser.parse_args()

    # 设置GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    cuda = torch.cuda.is_available()
    savedir = args.model

    # 创建结果文件夹
    os.makedirs(args.net1_result_dir, exist_ok=True)

    # 加载模型
    from network_dstfn_v1 import NET1
    model = NET1(args)

    device = torch.device('cuda:0' if args.device == 0 and cuda else 'cpu')
    print(f"========== 运行在 {device.type.upper()} 上 ==========")
    print(f"补丁大小：高分辨率 {args.patch_size_hr}×{args.patch_size_hr}，低分辨率 {args.patch_size_lr}×{args.patch_size_lr}")

    model = model.to(device)

    # 加载预训练权重
    initial_epoch = find_checkpoint(savedir)
    if initial_epoch > 0:
        print(f'==> 加载 epoch {initial_epoch:03d} 的模型')
        model_path = os.path.join(savedir, f'model_{initial_epoch:03d}.pth')
        if device.type == 'cpu':
            model_state = torch.load(model_path, map_location=device)
            if hasattr(model_state, 'module'):
                model.load_state_dict(model_state.module.state_dict())
            else:
                model.load_state_dict(model_state.state_dict())
        else:
            model = torch.load(model_path)
            model = model.to(device)

    model.eval()

    # 获取HR和LR文件夹中按日期匹配的文件对
    print("\n读取文件夹中的图像文件...")
    matched_pairs = get_matched_file_pairs(args.s2_hr_data_dir, args.s2_lr_data_dir, args.file_suffix)

    if not matched_pairs:
        raise ValueError(f"HR和LR文件夹中没有找到匹配的文件对")

    print(f"找到 {len(matched_pairs)} 对匹配的文件，开始批量处理...")
    total_start_time = time.time()

    # 批量处理每一对文件
    for idx, (hr_file, lr_file, date_str) in enumerate(matched_pairs):
        hr_filename = os.path.basename(hr_file)
        lr_filename = os.path.basename(lr_file)
        print(f"\n========== 处理第 {idx + 1}/{len(matched_pairs)} 对文件 ==========")
        print(f"日期: {date_str}")
        print(f"HR文件: {hr_filename}")
        print(f"LR文件: {lr_filename}")

        # 读取单对文件数据
        hr_geotrans, hr_proj, hr_width, hr_height, s2_hr_data = readtiff(hr_file)
        lr_geotrans, lr_proj, lr_width, lr_height, s2_lr_data = readtiff(lr_file)

        # 检查数据维度
        print(f"高分辨率数据形状: {s2_hr_data.shape}")
        print(f"低分辨率数据形状: {s2_lr_data.shape}")

        if s2_hr_data.shape[0] != args.ncha_s2_hr:
            raise ValueError(f"高分辨率数据通道数应为 {args.ncha_s2_hr}，但 {hr_filename} 实际为 {s2_hr_data.shape[0]}")
        if s2_lr_data.shape[0] != args.ncha_s2_lr:
            raise ValueError(f"低分辨率数据通道数应为 {args.ncha_s2_lr}，但 {lr_filename} 实际为 {s2_lr_data.shape[0]}")

        # 直接对整图分割为300×300补丁
        print(f"将整图分割为 {args.patch_size_hr}×{args.patch_size_hr} 补丁...")
        hr_patches, hr_coords = ImgDivide(
            s2_hr_data,
            patch_size_hei=args.patch_size_hr,
            patch_size_wid=args.patch_size_hr,
            overlap=args.block_overlap
        )
        lr_patches, lr_coords = ImgDivide(
            s2_lr_data,
            patch_size_hei=args.patch_size_lr,
            patch_size_wid=args.patch_size_lr,
            overlap=args.block_overlap
        )
        print(f"分割完成：高分辨率 {len(hr_patches)} 个补丁，低分辨率 {len(lr_patches)} 个补丁")

        # 创建数据集和数据加载器
        dataset = NET1Dataset(hr_patches, lr_patches)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0
        )

        # 批量推理补丁
        print("开始批量推理补丁...")
        result_patches = []
        with torch.no_grad():
            for batch_idx, (batch_hr, batch_lr) in enumerate(dataloader):
                batch_hr = batch_hr.to(device)
                batch_lr = batch_lr.to(device)

                batch_output = model(batch_hr, batch_lr)
                batch_output = batch_output.cpu().clamp_(0, 1).numpy()
                result_patches.append(batch_output)

                # 打印进度
                if (batch_idx + 1) % 5 == 0:
                    print(f"已处理 {batch_idx + 1}/{len(dataloader)} 个批次")

        # 合并所有补丁结果为整图
        print("合并补丁结果...")
        result_patches = np.vstack(result_patches)
        model_output = ImgMerge(
            result_patches,
            coords=hr_coords,  # 用HR补丁坐标确保对齐
            output_shape=(args.ncha_s2_lr, hr_height, hr_width),
            overlap=args.block_overlap
        )

        # 拼接HR原始数据和模型输出（7通道结果）
        # 输出6通道数据：前3通道=模型输出，后3通道=HR原始数据的后3通道
        final_result = np.zeros((6, hr_height, hr_width), dtype=np.float32)

        # 前3通道：模型输出（假设model_output为3通道，与需求一致）
        final_result[:3, :, :] = model_output

        # 后3通道：HR原始数据的后3个通道（从s2_hr_data[:args.ncha_s2_hr]中截取最后3个通道）
        # 适配args.ncha_s2_hr≥3的情况（如args.ncha_s2_hr=4则取索引1-3，=6则取索引3-5等）
        hr_latter_3ch = s2_hr_data[args.ncha_s2_hr - 3: args.ncha_s2_hr]
        final_result[3:, :, :] = hr_latter_3ch

        # 保存结果
        result_path = os.path.join(args.net1_result_dir, hr_filename)
        print(f"保存结果到: {result_path}")
        result_hwc = final_result.transpose(1, 2, 0)  # 转换为H×W×C格式
        writetiff(result_hwc, hr_geotrans, hr_proj, result_path)

        print(f"第 {idx + 1}/{len(matched_pairs)} 对文件处理完成！")

    total_elapsed_time = time.time() - total_start_time
    print(f"\n========== 所有文件处理完成 ==========")
    print(f"总处理文件对数: {len(matched_pairs)}")
    print(f"总耗时: {total_elapsed_time:.4f} 秒")
    print(f"结果保存路径: {args.net1_result_dir}")


if __name__ == '__main__':
    print = partial(print, flush=True)
    main()