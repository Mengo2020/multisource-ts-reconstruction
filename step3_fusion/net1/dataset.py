from torch.utils.data import Dataset
import numpy as np
from osgeo import gdal
import math

def pymat2mat(mat_py):
    [cha, hei, wid] = mat_py.shape
    mat = np.zeros((hei, wid, cha), dtype=float)
    for i in range(hei):
        for j in range(wid):
            mat[i, j, :] = mat_py[:, i, j]
    return mat


def mat_reshape(mat_in, hei_out, wid_out):
    [num, cha, hei, wid] = mat_in.shape
    mat_out = np.zeros((hei_out, wid_out, cha), dtype=float)
    for i in range(int(wid_out/wid)):
        for j in range(int(hei_out/hei)):
            mat_out[j*hei:(j+1)*hei, i*wid:(i+1)*wid, :] = pymat2mat(mat_in[j*int(wid_out/wid)+i, :, :, :].reshape(cha, hei, wid))
    return mat_out


def ImgDivide(img, patch_size_hei, patch_size_wid):
    [cha, hei, wid] = img.shape
    m = math.floor(hei/patch_size_hei)
    n = math.floor(wid/patch_size_wid)
    img_div = np.zeros((m*n, cha, patch_size_hei, patch_size_wid), dtype=np.float32)
    count = 0
    for i in range(m):
        for j in range(n):
            img_div[count, :, :, :] = img[:, i*patch_size_hei:patch_size_hei+i*patch_size_hei, j*patch_size_wid:patch_size_wid+j*patch_size_wid]
            count = count+1
    return img_div


def readtiff(fileName):
    dataset = gdal.Open(fileName)
    if dataset == None:
        print(fileName + "文件无法打开")

    im_width = dataset.RasterXSize
    im_height = dataset.RasterYSize
    im_geotrans = dataset.GetGeoTransform()  # 获取仿射矩阵信息
    im_proj = dataset.GetProjection()  # 获取投影信息
    im_data = dataset.ReadAsArray(0, 0, im_width, im_height)
    return im_geotrans, im_proj, im_width, im_height, im_data


def readtiffs(fileName):
    dataset = gdal.Open(fileName)
    if dataset == None:
        print(fileName + "文件无法打开")
    im_width = dataset.RasterXSize
    im_height = dataset.RasterYSize
    im_data = dataset.ReadAsArray(0, 0, im_width, im_height)
    return im_data


def writetiff(im_data, im_geotrans, im_proj, path):
    if 'int8' in im_data.dtype.name:
        datatype = gdal.GDT_Byte
    elif 'int16' in im_data.dtype.name:
        datatype = gdal.GDT_UInt16
    else:
        datatype = gdal.GDT_Float32

    if len(im_data.shape) == 3:
        im_height, im_width, im_bands = im_data.shape
    elif len(im_data.shape) == 2:
        im_data = np.array([im_data])
    else:
        im_bands, (im_height, im_width) = 1, im_data.shape
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(path, im_width, im_height, im_bands, datatype)
    dataset.SetGeoTransform(im_geotrans)  # 写入仿射变换参数
    dataset.SetProjection(im_proj)  # 写入投影
    for i in range(im_bands):
        dataset.GetRasterBand(i+1).WriteArray(im_data[:, :, i])
    dataset = None



class NET1Dataset(Dataset):
    def __init__(self, s2_data1, s2_data2, s2_label):
        super(NET1Dataset, self).__init__()
        self.s2_data1 = s2_data1
        self.s2_data2 = s2_data2
        self.s2_label = s2_label

    def __getitem__(self, index):
        batch_s2_data1 = self.s2_data1[index]
        batch_s2_data2 = self.s2_data2[index]
        batch_s2_label = self.s2_label[index]
        return batch_s2_data1.float(), batch_s2_data2.float(), batch_s2_label.float()

    def __len__(self):
        return self.s2_label.size(0)


class NET2Dataset(Dataset):
    def __init__(self, s2_data, l8_data, l8_pan_data, l8_label):
        super(NET2Dataset, self).__init__()
        self.s2_data = s2_data
        self.l8_data = l8_data
        self.l8_pan_data = l8_pan_data
        self.l8_label = l8_label

    def __getitem__(self, index):
        batch_s2_data = self.s2_data[index]
        batch_l8_data = self.l8_data[index]
        batch_l8_pan_data = self.l8_pan_data[index]
        batch_l8_label = self.l8_label[index]
        return batch_s2_data.float(), batch_l8_data.float(), batch_l8_pan_data.float(), batch_l8_label.float()

    def __len__(self):
        return self.l8_label.size(0)

