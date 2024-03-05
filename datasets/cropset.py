import random
import os
import cv2
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
from common_utils.image import dilate_mask
from models.dinov1.get_attention import get_dino_models, get_attention_map

mvtectTexture1 = ["carpet", "grid"] #,  "carpet", "grid"
mvtectTexture2 = ["leather", "tile", "wood"] #, 
mvtectTexture  = mvtectTexture1 + mvtectTexture2
mvtectObject1  = ["bottle", "cable", "capsule", "metal_nut"] 
mvtectObject2  = ["hazelnut", "screw", "toothbrush", "transistor"]  #, ,
mvtectOther    = ["pill", "zipper"]
mvtectObject   = mvtectObject1 + mvtectObject2 
mvtectAll      = mvtectTexture + mvtectObject + mvtectOther


def get_valid_gpu(main_object, mvtectDebug):
    if main_object in mvtectDebug:
        gpu_id = 1
    elif main_object in mvtectTexture1:
        gpu_id = 4
    elif main_object in mvtectTexture2:
        gpu_id = 5
    elif main_object in mvtectObject1:
        gpu_id = 6
    elif main_object in mvtectObject2:
        gpu_id = 7

    return gpu_id

class CropSet(Dataset):
    """
    A dataset comprised of crops of a single image or several images.
    """
    def __init__(self, image, mask, crop_size, use_flip=True, dataset_size=5000):
        """
        Args:
            image (torch.tensor): The image to generate crops from.
                                  Can be of shape (C,H,W) or (B,C,H,W) in case of several images.
            crop_size (tuple(int, int)): The spatial dimensions of the crops to be taken.
            use_flip (bool):    Wheather to use horizontal flips of the image.
            dataset_size (int): The amount of images in a single epoch of training. For training datasets,
                                this should be a high number to avoid overhead from pytorch_lightning.
        """
        self.crop_size    = crop_size
        self.dataset_size = dataset_size
        self.use_flip     = use_flip

        '''
        transform_list = [transforms.RandomHorizontalFlip()] if use_flip else []
        transform_list += [
            transforms.RandomCrop(self.crop_size, pad_if_needed=False, padding_mode='constant'),
            transforms.Lambda(lambda img: (img[:3, ] * 2) - 1)
        ]
        self.transform = transforms.Compose(transform_list)
        '''

        mask_dilate = dilate_mask(mask, 5)
        mask_dilate = (mask_dilate > 0).float()

        self.img         = image
        self.mask        = mask
        self.mask_dilate = mask_dilate

    def __len__(self):
        return self.dataset_size
    
    def data_augmentation(self, img, mask, mask_dilate):
        # Random horizontal flip
        if self.use_flip and random.random() > 0.5:
            img         = img.flip(-1)
            mask        = mask.flip(-1)
            mask_dilate = mask_dilate.flip(-1)
        
        # Random vertical flip
        if self.use_flip and random.random() > 0.5:
            img         = img.flip(-2)
            mask        = mask.flip(-2)
            mask_dilate = mask_dilate.flip(-2)
        
        # Random crop
        i, j, h, w = transforms.RandomCrop.get_params(img, output_size=(self.crop_size, self.crop_size))
        img  = transforms.functional.crop(img, i, j, h, w)
        mask = transforms.functional.crop(mask, i, j, h, w)
        mask_dilate = transforms.functional.crop(mask_dilate, i, j, h, w)

        return img, mask, mask_dilate

    def __getitem__(self, item):
        # If the training is multi-image, choose one of them to get the crop from
        img  = self.img if len(self.img.shape) == 3 else random.choice(self.img)
        mask = self.mask if len(self.mask.shape) == 3 else random.choice(self.mask)
        mask_dilate = self.mask_dilate if len(self.mask_dilate.shape) == 3 else random.choice(self.mask_dilate)
        
        # Randomly flip and crop the image
        img_crop, mask_crop, mask_dilate = self.data_augmentation(img, mask, mask_dilate)
        
        # Normalize the image to [-1, 1]
        img_crop = (img_crop * 2) - 1
        img      = (img * 2) - 1

        # Return 
        return {'IMG': img_crop, 'MASK': mask_crop, 'gt_img': img, 'gt_mask': mask, 'gt_mask_dilate': mask_dilate}


class CropSetMvtec(Dataset):
    """
    A dataset comprised of crops of a single image or several images for mvtecAD dataset.
    """
    def __init__(self, root_path, image_size, use_flip=1, dataset_size=1000, crop_rate=0.95, 
                 main_object='bottle', sub_object='cap', b_single = False, device='cpu'):
        """
        Args:
            image_path (str): The image path to generate crops from
            image_size (tuple(int, int)): The spatial dimensions of the image to be resize.
            use_flip (bool):    Wheather to use horizontal flips of the image.
            dataset_size (int): The amount of images in a single epoch of training. For training datasets,
                                this should be a high number to avoid overhead from pytorch_lightning.
        """
        self.image_size   = image_size
        self.dataset_size = dataset_size if b_single else 100
        self.object_type  = self.get_object_type(main_object)
        self.image_path   = os.path.join(root_path, main_object, 'test', sub_object)
        self.mask_path    = os.path.join(root_path, main_object, 'ground_truth', sub_object)
        self.model        = get_dino_models(device)
        self.crop_rate    = crop_rate
        self.use_flip     = use_flip

        # 检查图片路径是否存在
        if not os.path.exists(self.image_path):
            raise ValueError(f'Image path {self.image_path} does not exist')
        
        # 检查mask路径是否存在
        if not os.path.exists(self.mask_path):
            raise ValueError(f'mask path {self.mask_path} does not exist')
    
        # 获取图片路径下的所有图片
        self.image_file_list = []
        if b_single:
            self.image_file_list.append(os.path.join(self.image_path, "000.png"))
        else:
            for file in os.listdir(self.image_path):
                if file.endswith(".png"):
                    self.image_file_list.append(os.path.join(self.image_path, file))
        
        # mask 路径 image的路径image更改为mask, aa.png --> aa_mask.png
        self.mask_file_list = []
        for file in self.image_file_list:
            mask_file = file.replace("/test/", "/ground_truth/")
            mask_file = mask_file.replace(".png", "_mask.png")
            self.mask_file_list.append(mask_file)

        # 读取和处理所有图片
        self.image_list = []
        self.mask_list  = []
        self.mask_dilate_list = []
        self.attention_list   = []
        for i in range(len(self.image_file_list)):
            
            # --------------- image file ----------------
            image_file = self.image_file_list[i]
            if not os.path.exists(image_file):
                break           
            image = cv2.imread(image_file, cv2.IMREAD_COLOR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (image_size[0], image_size[1]), interpolation=cv2.INTER_CUBIC)
            
            attention_map = get_attention_map(self.model, image, image_size, device)
            attention_map = np.asarray(np.expand_dims(attention_map, axis=-1), dtype=np.float32)
            self.attention_list.append(attention_map)
            
            image = np.asarray(image, dtype=np.float32) / 255.0
            self.image_list.append(image)

            # --------------- mask file ----------------
            mask_file = self.mask_file_list[i]
            if os.path.exists(mask_file):
                mask  = cv2.imread(mask_file,  cv2.IMREAD_GRAYSCALE) 
                mask  = cv2.resize(mask,  (image_size[0], image_size[1]), interpolation=cv2.INTER_CUBIC)
                mask[mask > 0] = 1
            else:
                mask = np.zeros((image_size[0], image_size[1]))
            mask  = np.asarray(np.expand_dims(mask, axis=-1), dtype=np.float32)
            self.mask_list.append(mask)

            # --------------- mask dilate ----------------
            kernel      = self.get_dilate_kernel(main_object, mask)
            mask_dilate = cv2.dilate(mask, kernel)
            mask_dilate[mask_dilate > 0] = 1
            mask_dilate = np.asarray(np.expand_dims(mask_dilate, axis=-1), dtype=np.float32)
            self.mask_dilate_list.append(mask_dilate)

        self.dataset_size = self.dataset_size * len(self.image_list)


    def get_dilate_kernel(self, main_object, mask):
        
        inner_mask = mask.copy()
        inner_mask[mask > 0] = 255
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

        defect_radius = np.mean(radius_list)
        kernel_size   = int(defect_radius/2)*2 + 1
        
        object_type = self.get_object_type(main_object)
        if object_type == 'texture':
            ksize  = min(max(kernel_size, 41), 71)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
        else:
            ksize  = min(max(kernel_size, 41), 51)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
        return kernel
    
    def get_object_type(self, main_object):
        self.texture_list = ['carpet' ,'grid', 'leather', 'tile', 'wood']
        self.object_list  = ['bottle', 'cable', 'capsule', 'hazelnut', 'metal_nut', 'pill', 'screw', 'toothbrush', 'transistor', 'zipper']

        object_type = 'object'
        if main_object in self.object_list:
            object_type = 'object'
        
        if main_object in self.texture_list:
            object_type = 'texture'

        return object_type

    def __len__(self):
        return self.dataset_size
    
    def get_crop_position(self, image_size, crop_min, crop_max):
        crop_rate = random.uniform(crop_min, crop_max)
        crop_size = int(image_size[0] * crop_rate / 8) * 8, int(image_size[1] * crop_rate / 8) * 8

        # 生成随机的crop位置
        x = random.randint(0, image_size[0] - crop_size[0])
        y = random.randint(0, image_size[1] - crop_size[1])

        return x, y, crop_size[0], crop_size[1]
    
    def crop_image(self, img, mask, mask_dilate, attent_map, crop_size):
        img_crop         = img[crop_size[0]:crop_size[0]+crop_size[2],  crop_size[1]:crop_size[1]+crop_size[3], :]
        img_crop         = img_crop.copy()
        mask_crop        = mask[crop_size[0]:crop_size[0]+crop_size[2], crop_size[1]:crop_size[1]+crop_size[3], :]
        mask_crop        = mask_crop.copy()
        mask_dilate_crop = mask_dilate[crop_size[0]:crop_size[0]+crop_size[2], crop_size[1]:crop_size[1]+crop_size[3], :]
        mask_dilate_crop = mask_dilate_crop.copy()
        attent_crop      = attent_map[crop_size[0]:crop_size[0]+crop_size[2], crop_size[1]:crop_size[1]+crop_size[3],:]
        attent_crop      = attent_crop.copy()

        img_crop         = img_crop.transpose((2, 0, 1))  
        mask_crop        = mask_crop.transpose((2, 0, 1))
        mask_dilate_crop = mask_dilate_crop.transpose((2, 0, 1))
        attent_crop      = attent_crop.transpose((2, 0, 1))

        return img_crop, mask_crop, mask_dilate_crop, attent_crop
    
    def random_flip(self, img, mask, mask_dilate, attent_map):
        # Random horizontal flip
        if random.random() > 0.5 and self.use_flip:
            img         = np.flip(img, axis=-2)
            img         = img.copy()
            mask        = np.flip(mask, axis=-2)
            mask        = mask.copy()
            mask_dilate = np.flip(mask_dilate, axis=-2)
            mask_dilate = mask_dilate.copy()
            attent_map  = np.flip(attent_map, axis=-2)
            attent_map  = attent_map.copy()
        
        # Random vertical flip
        if random.random() > 0.5 and self.use_flip:
            img         = np.flip(img, axis=-3)
            img         = img.copy()
            mask        = np.flip(mask, axis=-3)
            mask        = mask.copy()
            mask_dilate = np.flip(mask_dilate, axis=-3)
            mask_dilate = mask_dilate.copy()
            attent_map  = np.flip(attent_map, axis=-3)
            attent_map  = attent_map.copy()

        return img, mask, mask_dilate, attent_map

    def __getitem__(self, item):        
        # 计算item/len(self.image_list)的余数
        item = item % len(self.image_list)

        # get random crop function
        crop_size = self.get_crop_position(self.image_size, self.crop_rate-0.0, self.crop_rate+0.0)

        # src image
        img         = self.image_list[item] 
        mask        = self.mask_list[item] 
        mask_dilate = self.mask_dilate_list[item]
        attent_map  = self.attention_list[item]
        img_mask    = img * mask
        img_mask_dilate = img * mask_dilate

        # flip
        if self.use_flip:
            img, mask, mask_dilate, attent_map = self.random_flip(img, mask, mask_dilate, attent_map)

        # [0, 1] --> [-1, 1]
        img = (img * 2) - 1
        
        # crop image
        img_crop, mask_crop, mask_dilate_crop, attent_crop = self.crop_image(img, mask, mask_dilate, attent_map, crop_size)

        return {'IMG': img_crop, 'MASK': mask_crop, 'MASK_DILATE': mask_dilate_crop, 'ATTENTION': attent_crop,
                'IMG_GT': img, 'MASK_GT': mask, 'MASK_GT_DILATE': mask_dilate}
