import os
import torch
import torchvision
import random
import numpy as np
import tifffile  # 用于读取多波段TIFF文件

IMG_EXTENSIONS = ['.jpg', '.JPG', '.jpeg', '.JPEG',
                  '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP', '.tif', '.TIF', '.tiff', '.TIFF']


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def get_paths_from_images(path):
    assert os.path.isdir(path), '{:s} is not a valid directory'.format(path)
    images = []
    for dirpath, _, fnames in sorted(os.walk(path)):
        for fname in sorted(fnames):
            if is_image_file(fname):
                img_path = os.path.join(dirpath, fname)
                images.append(img_path)
    assert images, '{:s} has no valid image file'.format(path)
    return sorted(images)


def read_multiband_tiff(path):
    """读取多波段TIFF文件，返回CxHxW格式的numpy数组"""
    img = tifffile.imread(path)
    if len(img.shape) == 2:  # 单通道图像
        img = np.expand_dims(img, axis=0)  # 变为[1, H, W]
    else:
        img = np.transpose(img, (2, 0, 1))  # 从HxWxC变为CxHxW
    return img


def transform_augment(img, split='val', min_max=(0, 1)):
    """专门处理多波段SR图像的增强函数"""
    if isinstance(img, np.ndarray):
        # 转换为张量 [C, H, W]
        tensor = torch.from_numpy(img).float()
    else:
        tensor = torchvision.transforms.functional.to_tensor(img)

    if split == 'train':
        # 应用水平翻转增强
        if random.random() > 0.5:
            tensor = torch.flip(tensor, dims=[-1])  # 水平翻转
        if random.random() > 0.5:
            tensor = torch.flip(tensor, dims=[-2])  # 垂直翻转

    # 归一化到指定范围
    tensor = tensor * (min_max[1] - min_max[0]) + min_max[0]
    return tensor
