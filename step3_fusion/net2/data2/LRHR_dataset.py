from PIL import Image
from torch.utils.data import Dataset
import random
import data2.util as Util
import numpy as np
import os


def get_quarter(date_str):
    """根据日期YYYYMMDD判断季度"""
    month = int(date_str[4:6])
    if month <= 3:
        return "Q1"
    elif month <= 6:
        return "Q2"
    elif month <= 9:
        return "Q3"
    else:
        return "Q4"


def get_ad_path_for_date(sr_date_str, ad_dir):
    """根据sr影像日期自动匹配对应季度的AD文件"""
    year = sr_date_str[:4]
    quarter = get_quarter(sr_date_str)
    ad_filename = f"{year}{quarter}_median.tif"
    return os.path.join(ad_dir, ad_filename)


class LRHRDataset(Dataset):
    def __init__(self, dataroot, datatype, l_resolution=64, r_resolution=288, split='train', data_len=-1, need_LR=False,
                 img_mask='no'):
        self.datatype = datatype
        self.l_res = l_resolution
        self.r_res = r_resolution
        self.data_len = data_len
        self.need_LR = need_LR
        self.split = split
        self.patch_size = 288  # 子块尺寸

        if datatype == 'img':
            self.sr_path = Util.get_paths_from_images(f'{dataroot}/sr')
            self.hr_path = Util.get_paths_from_images(f'{dataroot}/sr')
            self.ad_dir = f'{dataroot}/AD'
            self.PAN_path = Util.get_paths_from_images(f'{dataroot}/PAN')

            if img_mask == 'no':
                self.hr_mask_path = ''
            if self.need_LR:
                self.lr_path = Util.get_paths_from_images(f'{dataroot}/../预处理影像/L30')

            # 原始数据集总长度（HR影像数量为基准）
            self.dataset_len = len(self.hr_path)
            # 应用data_len限制
            if self.data_len <= 0:
                self.data_len = self.dataset_len
            else:
                self.data_len = min(self.data_len, self.dataset_len)

            # --------------------------
            # 核心：自适应逻辑（自动适配任何原始尺寸）
            # --------------------------
            # 读取第一张影像，自动获取原始尺寸（不用硬编码H,W）
            first_hr_img = Util.read_multiband_tiff(self.hr_path[0])  # (C, H, W)
            self.H, self.W = first_hr_img.shape[1], first_hr_img.shape[2]  # 自动获取H,W
            del first_hr_img  # 释放内存

            # 保存原始文件名（不含扩展名）
            self.img_names = []
            for p in self.hr_path:
                self.img_names.append(os.path.splitext(os.path.basename(p))[0])

            self.step = 256  # 步长256，重叠32px，消除边界痕迹
            # 若步长为0（原始尺寸≤子块尺寸），步长设为原始尺寸（分1块）
            self.step = max(self.step, 1)

            # 自动计算分块数量（行/列），确保覆盖全图
            self.n_row = (self.H - self.patch_size + self.step - 1) // self.step + 1  # 向上取整
            self.n_col = (self.W - self.patch_size + self.step - 1) // self.step + 1
            self.patches_per_img = self.n_row * self.n_col  # 单张影像总块数（自动计算）

            # --------------------------
            # 优化：懒加载缓存（仅保留当前影像，节省内存）
            # --------------------------
            self.preloaded_data = {}  # 缓存字典：{img_idx: 影像数据}
        else:
            raise NotImplementedError(f'data_type [{datatype}] is not recognized.')

    def __len__(self):
        # 总长度 = 实际使用的原始影像数 × 自动计算的分块数
        return self.data_len * self.patches_per_img

    def __getitem__(self, index):
        # 1. 计算当前索引对应的原始影像和子块位置
        img_idx = index // self.patches_per_img  # 原始影像索引
        patch_idx = index % self.patches_per_img  # 子块编号

        # 2. 自动计算子块左上角坐标（适配任何尺寸）
        row = patch_idx // self.n_col
        col = patch_idx % self.n_col
        x = row * self.step
        y = col * self.step

        # 边界保护：最后一块可能超出原始尺寸，自动调整到原始边界
        x_end = min(x + self.patch_size, self.H)
        y_end = min(y + self.patch_size, self.W)
        # 若最后一块不足288，向左/上偏移（确保子块尺寸仍是288，避免模型输入维度不匹配）
        if x_end - x < self.patch_size:
            x = max(0, self.H - self.patch_size)
            x_end = self.H
        if y_end - y < self.patch_size:
            y = max(0, self.W - self.patch_size)
            y_end = self.W

        # --------------------------
        # 优化核心：懒加载（仅加载当前影像，用完自动释放旧影像）
        # --------------------------
        if img_idx not in self.preloaded_data:
            # 清空旧缓存（仅保留当前影像，最大化节省内存）
            self.preloaded_data.clear()

            # 获取SR影像日期，自动匹配对应季度的AD文件
            sr_date_str = self.img_names[img_idx]  # 如 "20240108"
            ad_path = get_ad_path_for_date(sr_date_str, self.ad_dir)

            # 加载当前影像并缓存
            self.preloaded_data[img_idx] = {
                'SR': Util.read_multiband_tiff(self.sr_path[img_idx]),
                'HR': Util.read_multiband_tiff(self.hr_path[img_idx]),
                'AD': Util.read_multiband_tiff(ad_path),  # 自动匹配AD
                'PAN': Util.read_multiband_tiff(self.PAN_path[img_idx])
            }
            # 若需要LR，同步加载
            if self.need_LR:
                self.preloaded_data[img_idx]['LR'] = Util.read_multiband_tiff(self.lr_path[img_idx])

        # 3. 从内存缓存读取影像并裁剪子块（无需读磁盘）
        img_data = self.preloaded_data[img_idx]
        img_SR_patch = img_data['SR'][:, x:x_end, y:y_end]  # (C, 288, 288)
        img_HR_patch = img_data['HR'][:, x:x_end, y:y_end]
        img_AD_patch = img_data['AD'][:, x:x_end, y:y_end]
        img_PAN_patch = img_data['PAN'][:, x:x_end, y:y_end]

        # 若需要LR，同步裁剪
        if self.need_LR:
            img_LR_patch = img_data['LR'][:, x:x_end, y:y_end]

        # 4. 返回子块数据+位置信息（用于后续合并）
        result = {
            'HR': img_HR_patch,
            'SR': img_SR_patch,
            'AD': img_AD_patch,
            'PAN': img_PAN_patch,
            'ImgIndex': img_idx,
            'ImgName': self.img_names[img_idx],
            'Pos': (x, y)
        }
        if self.need_LR:
            result['LR'] = img_LR_patch
        return result
