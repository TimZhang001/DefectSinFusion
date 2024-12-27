import os
import tempfile

import numpy as np
import torch
from PIL import Image
import cv2
from common_utils.perlin import reshape_get_valid_mask

#from IPython.display import display


__all__ = ['to_numpy', 'np2pt', 'pt2np', 'imread', 'imwrite', 'imshow']

_BOUNDS = (0.0, 1.0)


def to_numpy(tensor, clone=True):
    tensor = tensor.detach()
    tensor = tensor.clone() if clone else tensor
    return tensor.cpu().numpy()


def np2pt(arr):
    if arr.ndim == 2:
        arr = arr[:, :, None]
    return torch.tensor(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def pt2np(tensor):
    return to_numpy(tensor.squeeze(0).permute(1, 2, 0))


def _img_to_float32(image, bounds):
    vmin, vmax = bounds
    image = np.asarray(image, dtype=np.float32) / 255.0
    image = np.clip((vmax - vmin) * image + vmin, vmin, vmax)
    return image


def _torch_to_np(image):
    image = to_numpy(image)
    if image.ndim == 3:
        image = image.transpose((1, 2, 0))
    elif image.ndim == 4:
        image = image.transpose((0, 2, 3, 1))
    else:
        raise ValueError()
    return image


def _img_to_uint8(image, bounds):
    if isinstance(image, torch.Tensor):
        image = _torch_to_np(image)

    if image.dtype != np.uint8:
        vmin, vmax = bounds
        image = (image.astype(np.float32) - vmin) / (vmax - vmin)
        image = (image * 255.0).round().clip(0, 255).astype(np.uint8)
    return image


def _check_path(path):
    path = os.path.abspath(path)
    if not os.path.exists(os.path.dirname(path)):
        os.makedirs(os.path.dirname(path))
    return path


## Image
def imread(fname, bounds=_BOUNDS, mode='RGB', imagesize= 256, pt=True, **kwargs):
    # image = image_to_array(load_img(fname, **kwargs))
    image = Image.open(fname, **kwargs).convert(mode=mode)
    
    # resize
    image = image.resize((imagesize, imagesize), Image.BICUBIC)

    image = _img_to_float32(image, bounds)
    if pt:
        image = np2pt(image)
    return image


def imwrite(fname, image, bounds=_BOUNDS, **kwargs):
    fname = _check_path(fname)
    image = _img_to_uint8(image, bounds)
    image = Image.fromarray(image)
    image.save(fname, **kwargs)



def _imshow(image, bounds, *, fname=None):
    raise NotImplementedError()


def imshow(img, bounds=_BOUNDS, **kwargs):
    if len(img.shape) == 4 and img.shape[0] == 1:
        img = img.squeeze(0)
    if len(img.shape) == 3 and img.shape[-1] == 1:
        img = img.squeeze(-1)

    return _imshow(img, bounds, **kwargs)


def tensor2npimg(x, vmin=-1, vmax=1, normmaxmin=False, to_numpy=True):
    """tensor in [-1,1] (1x3xHxW) --> numpy image ready to plt.imshow"""
    if normmaxmin:
        vmin = x.min().item()
        vmax = x.max().item()
    final = x[0].add(-vmin).div(vmax-vmin).mul(255).add(0.5).clamp(0, 255)

    if to_numpy:
        final = final.permute(1, 2, 0)
        # if input has 1-channel, pass grayscale to numpy
        if final.shape[-1] == 1:
            final = final[:,:,0]
        return final.to('cpu', torch.uint8).numpy()
    else:
        return final.to('cpu', torch.uint8)


torch255tonpimg = lambda x: x[0].add(0.5).clamp(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()


###############################################################################
#                   Image Basic Process.
###############################################################################
def dilate_mask(mask, kernel_size=5):
    kernel = torch.ones(1, 1, kernel_size, kernel_size)
    mask   = mask.unsqueeze(1) if len(mask.shape) == 3 else mask
    mask   = torch.nn.functional.conv2d(mask, kernel, padding=kernel_size//2)
    mask   = mask > 0
    return mask.squeeze(1)


def select_mask_with_object_painting(bObject, x_mask, Painting_param=None):
    assert Painting_param is not None, 'Painting_param is None'
    assert bObject, 'bObject is False'

    # x_mask 为生成的mask
    # gt_mask 为真实的mask
    # gt_mask_dilate 为真实的mask进行膨胀操作
    
    gt_mask        = Painting_param.get('gt_mask')
    gt_mask_dilate = Painting_param.get('gt_mask_dilate')

    x_mask_new     = x_mask.clone()
    x_mask_dilate  = x_mask.clone()

    # 如果x_mask为0，x_mask_new为gt_mask，否则x_mask_new为x_mask与gt_mask的交集
    for idx in range(0, x_mask.shape[0]):
        # x_mask_new为x_mask与gt_mask的交集
        if x_mask[idx].sum() > 0:
            x_mask_new[idx]    = x_mask[idx] * gt_mask
            x_mask_dilate[idx] = x_mask[idx] * gt_mask_dilate

            x_mask_new[idx]    = torch.nn.functional.max_pool2d(x_mask_new[idx],    kernel_size=11, stride=1, padding=5)
            x_mask_dilate[idx] = torch.nn.functional.max_pool2d(x_mask_dilate[idx], kernel_size=11, stride=1, padding=5)

    return x_mask_new, x_mask_dilate

def select_mask_normal(bObject, x_mask, Painting_param=None):
    device = x_mask.device
    
    # to cpu
    x_mask_cpu    = x_mask.cpu().numpy().astype(np.uint8)
    x_mask_new    = np.zeros_like(x_mask_cpu)
    x_mask_dilate = np.zeros_like(x_mask_new)

    for idx in range(0, x_mask_cpu.shape[0]):
        cur_mask     = x_mask_cpu[idx][0]   
        if bObject:
            cur_mask_new = cur_mask.copy()
        else:
            cur_mask_new = reshape_get_valid_mask(cur_mask, defect_min_ratio=0.001, defect_max_ratio=0.25)
                
        # find contours
        contours, _  = cv2.findContours(cur_mask_new, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_num    = len(contours)

        # 随机选择缺陷的数量 挑选缺陷
        select_num  = np.random.randint(2, 6)
        select_prob = min(select_num/max(valid_num,1), 1.0)
        for contour in contours:
            if np.random.rand() > select_prob:
                cv2.fillPoly(cur_mask_new, pts=[contour], color=0)

        x_mask_new[idx][0] = cur_mask_new

        # 进行膨胀 保留一点背景
        if bObject:
            x_mask_dilate[idx][0] = cv2.dilate(cur_mask_new, np.ones((3, 3), np.uint8), iterations=1)
        else:
            x_mask_dilate[idx][0] = cur_mask_new
    
    # to tensor
    x_mask_new = torch.from_numpy(x_mask_new).to(device)
    x_mask_new = x_mask_new.float()

    x_mask_dilate = torch.from_numpy(x_mask_dilate).to(device)
    x_mask_dilate = x_mask_dilate.float()

    # 如果没有缺陷，或者生成的缺陷为空，直接返回原始的mask
    if valid_num == 0 and Painting_param is not None:
        gt_mask = Painting_param.get('gt_mask')
        if gt_mask is not None:
            x_mask_new    = gt_mask.repeat(x_mask.shape[0], 1, 1, 1)
            x_mask_dilate = x_mask

    return x_mask_new, x_mask_dilate


def select_mask(bObject, x_mask, Painting_param=None):
    if bObject and Painting_param is not None:
        x_mask_new, x_mask_dilate = select_mask_with_object_painting(bObject, x_mask, Painting_param)
    else:
        x_mask_new, x_mask_dilate = select_mask_normal(bObject, x_mask, Painting_param)

    return x_mask_new, x_mask_dilate
    

def get_sample_dilate_kernel(object_type, mask):
        
    # 如果是mask是tensor先转化为numpy
    if isinstance(mask, torch.Tensor):
        inner_mask = mask.cpu().numpy()
    else:
        inner_mask = mask.copy()

    # 如果shape是(1, 1, 256, 256)的形式，需要转化为(256, 256)
    if len(inner_mask.shape) == 4:
        inner_mask = inner_mask[0][0]

    inner_mask[inner_mask > 0] = 255
    inner_mask = inner_mask.astype(np.uint8)

    # 获取source_mask中所有的连通域
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inner_mask, connectivity=8)

    # 忽略背景（标签为0）
    radius_list = []
    for label in range(1, num_labels):
        
        _,_,_,_, area = stats[label]
        radius1       = np.sqrt(area)
        contour, _    = cv2.findContours((labels == label).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contour) == 1:
            radius_list.append(radius1)
        else:
            for nums in range(0, len(contour)):
                cur_area = cv2.contourArea(contour[nums])
                radius2  = np.sqrt(cur_area)
                radius_list.append(radius2)

    # 缺陷的半径 如果超过5个，选择top3的平均值
    if len(radius_list) > 5:
        radius_list = sorted(radius_list, reverse=True)[:3]
    defect_radius = np.mean(radius_list)

    # 根据缺陷的半径，获取膨胀的kernel，缺陷半径越大，膨胀的kernel越小
    if defect_radius > 80:
        kernel_size = 7
    elif defect_radius > 40:
        kernel_size = 41
    elif defect_radius > 20:
        kernel_size = 51
    else:
        kernel_size = 61    
        
    return kernel_size