import torch
import data2 as Data
import model as Model
import argparse
import logging
import core.logger as Logger
from tensorboardX import SummaryWriter
import os
import sys
import numpy as np
import time
import tifffile
import rasterio
import gc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from project_config import FUSION_DIR  # noqa: E402

# 默认输出目录（跟随 project_config 的数据根，随 BBB_DATA_ROOT 迁徙）
DEFAULT_OUTPUT_DIR = str(FUSION_DIR / "L10")

# ------------------------------------------------------------------
# 合并单个图像的所有子块
# ------------------------------------------------------------------
def merge_single_image(patches, original_H, original_W, patch_size=288):
    """
    将同一图像的所有子块拼接成完整图像
    patches: list of dict，每个元素包含 'pos' (x,y) 和 'data' (H,W,C)
    返回: numpy数组 (H,W,C)
    """
    if not patches:
        return None
    C = patches[0]['data'].shape[2]
    merged = np.zeros((original_H, original_W, C), dtype=np.float32)
    count = np.zeros((original_H, original_W), dtype=np.float32)

    for patch in patches:
        x, y = patch['pos']
        patch_data = patch['data']
        x_end = min(x + patch_size, original_H)
        y_end = min(y + patch_size, original_W)
        h_eff = x_end - x
        w_eff = y_end - y
        merged[x:x_end, y:y_end, :] += patch_data[:h_eff, :w_eff, :]
        count[x:x_end, y:y_end] += 1

    count[count == 0] = 1
    merged = merged / count[..., np.newaxis]
    return merged


# ------------------------------------------------------------------
# 保存完整图像（启用无损压缩，保留地理参考）
# ------------------------------------------------------------------
def save_complete_image(img_array, img_name, result_path, ref_path=None):
    """
    将合并后的完整图像保存为 TIFF，使用原始文件名，启用无损压缩
    img_array: (H, W, C) numpy array
    ref_path: 参考影像路径（用于获取地理参考信息）
    """
    tif_path = os.path.join(result_path, f'{img_name}.tif')

    if ref_path and os.path.exists(ref_path):
        try:
            with rasterio.open(ref_path) as src:
                profile = src.profile.copy()
                profile.update(
                    height=img_array.shape[0],
                    width=img_array.shape[1],
                    count=img_array.shape[2],
                    dtype='float32',
                    driver='GTiff',
                    nodata=0.0,
                    compress='deflate',
                    zlevel=6
                )
            with rasterio.open(tif_path, 'w', **profile) as dst:
                for i in range(img_array.shape[2]):
                    dst.write(img_array[:, :, i].astype(np.float32), i + 1)
            logging.getLogger('base').info(f'Saved Complete Image (with georef): {tif_path}')
            return
        except Exception as e:
            logging.getLogger('base').warning(f'Failed to save with georef: {e}, fallback to tifffile')

    tifffile.imwrite(
        tif_path,
        img_array,
        dtype='float32',
        photometric='minisblack',
        planarconfig='contig',
        compression='zlib',
        bigtiff=False
    )
    logging.getLogger('base').info(f'Saved Complete Image: {tif_path}, Shape: {img_array.shape}')


# ------------------------------------------------------------------
# 主程序
# ------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, default='config/sr_diffusion_infer_x4.json',
                        help='JSON file for configuration')
    parser.add_argument('-p', '--phase', type=str, choices=['val'], help='val(generation)', default='val')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)
    parser.add_argument('-debug', '-d', action='store_true')
    parser.add_argument('-log_infer', action='store_true')
    parser.add_argument('-o', '--output', type=str, default=DEFAULT_OUTPUT_DIR,
                        help='Output directory for results')
    args = parser.parse_args()
    opt = Logger.parse(args)
    opt = Logger.dict_to_nonedict(opt)

    # 用 project_config 的数据根覆盖 JSON 里的 dataroot（支持 BBB_DATA_ROOT 迁徙）
    if 'val' in opt.get('datasets', {}):
        opt['datasets']['val']['dataroot'] = str(FUSION_DIR)

    # 强制所有数据集的 batch_size 为 1
    for phase, dataset_opt in opt['datasets'].items():
        if 'batch_size' in dataset_opt and dataset_opt['batch_size'] != 1:
            logging.warning(f"Forcing batch_size to 1 in {phase} dataset to avoid errors.")
            dataset_opt['batch_size'] = 1

    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    Logger.setup_logger(None, opt['path']['log'],
                        'train', level=logging.INFO, screen=True)
    Logger.setup_logger('val', opt['path']['log'], 'val', level=logging.INFO)
    logger = logging.getLogger('base')
    logger.info(Logger.dict2str(opt))
    tb_logger = SummaryWriter(log_dir=opt['path']['tb_logger'])

    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'val':
            val_set = Data.create_dataset(dataset_opt, phase)
            val_loader = Data.create_dataloader(val_set, dataset_opt, phase)
    logger.info('Initial Dataset Finished')
    original_H, original_W = val_set.H, val_set.W
    logger.info(f'Original Image Size: {original_H}×{original_W}')

    diffusion = Model.create_model(opt)
    logger.info('Initial Model Finished')
    diffusion.set_new_noise_schedule(
        opt['model']['beta_schedule']['val'], schedule_phase='val')

    logger.info('Begin Model Inference.')
    test_times = []

    result_path = args.output
    os.makedirs(result_path, exist_ok=True)
    logger.info(f'Output directory: {result_path}')

    # 逐图像合并变量
    current_img_idx = None
    current_img_name = None
    current_sr_path = None
    current_patches = []
    total_images = len(val_set)
    processed_images = set()

    for batch_idx, val_data in enumerate(val_loader):
        img_idx = val_data.pop('ImgIndex').item()
        img_name = val_data.pop('ImgName')[0] if isinstance(val_data.get('ImgName'), list) else val_data.pop('ImgName')
        pos_tensor = val_data.pop('Pos')
        x, y = pos_tensor[0].item(), pos_tensor[1].item()
        pos = (x, y)

        # 检测图像切换
        if current_img_idx is not None and img_idx != current_img_idx:
            logger.info(f'Switching from image {current_img_name} to {img_name}. Merging previous...')
            merged = merge_single_image(current_patches, original_H, original_W)
            if merged is not None:
                save_complete_image(merged, current_img_name, result_path, current_sr_path)
                processed_images.add(current_img_idx)
            current_patches.clear()
            gc.collect()

        current_img_idx = img_idx
        current_img_name = img_name
        current_sr_path = val_set.sr_path[img_idx] if hasattr(val_set, 'sr_path') and img_idx < len(val_set.sr_path) else None

        # 推理
        diffusion.feed_data(val_data)
        tic = time.time()
        diffusion.test(continous=True)
        toc = time.time()
        test_times.append(toc - tic)

        visuals = diffusion.get_current_visuals()
        sr_tensor = visuals['SR'][-1]
        sr_array = sr_tensor.cpu().float().numpy()
        sr_array = np.clip(sr_array, 0, 1)
        sr_array = np.transpose(sr_array, (1, 2, 0))

        current_patches.append({'pos': pos, 'data': sr_array})
        logger.info(f'Processed Patch - Img: {img_name}, Pos: {pos}, Shape: {sr_array.shape}')

    # 处理最后一个图像
    if current_patches:
        logger.info(f'Merging final image {current_img_name}...')
        merged = merge_single_image(current_patches, original_H, original_W)
        if merged is not None:
            save_complete_image(merged, current_img_name, result_path, current_sr_path)
            processed_images.add(current_img_idx)
        current_patches.clear()
        gc.collect()

    if len(processed_images) != total_images:
        logger.warning(f'Processed {len(processed_images)} images, but expected {total_images}.')
        missing = set(range(total_images)) - processed_images
        logger.warning(f'Missing image indices: {missing}')

    avg_test_time = np.mean(test_times) if test_times else 0.0
    total_patches = len(test_times)
    logger.info(f'Total Processed Patches: {total_patches}')
    logger.info(f'Total Merged Complete Images: {len(processed_images)}')
    logger.info('Average test time per patch: %0.6e' % (avg_test_time))

    tb_logger.close()
    logger.info('Inference completed.')