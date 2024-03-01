import os

import torch
from tqdm import tqdm
from common_utils.image import imread, get_sample_dilate_kernel
from config import *
from diffusion.diffusion_utils import save_diffusion_sample
from datasets.cropset import mvtectTexture1, mvtectTexture2, mvtectTexture, mvtectObject1, mvtectObject2, mvtectObject, mvtectAll, get_valid_gpu
from models.denoise_model import create_diffusion_model

mvtectDebug = ["bottle"]

def get_model_path(cfg):
    model_path = os.path.join(cfg.lightning_logs, cfg.model_name, cfg.training_target, 
                              cfg.main_object, cfg.sub_object, 'checkpoints', 'last.ckpt')
    return model_path

def create_sample_directory(cfg, extra_path=''):
    sample_directory = os.path.join(cfg.output_dir, cfg.model_name, cfg.training_target,
                                    cfg.main_object, cfg.sub_object, extra_path)
    os.makedirs(sample_directory, exist_ok=True)
    print(f'Sample directory: {sample_directory}')
    return sample_directory


def get_image_and_mask(cfg):
    target_path  = os.path.join(cfg.image_path, cfg.main_object, 'test')
    image = imread(f'{target_path}/{cfg.sub_object}/000.png', imagesize=256)
    image = image * 2 - 1
    image = image.to(cfg.device)

    mask_path   = os.path.join(cfg.image_path, cfg.main_object, 'ground_truth')
    mask        = imread(f'{mask_path}/{cfg.sub_object}/000_mask.png', mode="L", imagesize=256)
    kernel_size = get_sample_dilate_kernel(None, mask)
    padding     = (kernel_size - 1) // 2
    mask        = mask.to(cfg.device)
    mask        = (mask > 0).float()

    # 对mask进行膨胀操作
    mask_dilate = torch.nn.functional.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=padding)

    # repeat image and mask to batch size
    image       = torch.repeat_interleave(image, 1, dim=0)
    mask        = torch.repeat_interleave(mask, 1, dim=0)
    mask_dilate = torch.repeat_interleave(mask_dilate, 1, dim=0)

    defect_dilate = image * mask_dilate
    defect        = image * mask
    
    # defect_dilate 和 defect在水平方向进行拼接
    defect_dilate = torch.cat([defect_dilate, defect], dim=3)

    batch = {'IMG': image, 'MASK': mask, 'MASK_DILATE': mask_dilate}

    return batch


def generate_samples(cfg, batch):
    """
    Generates diverse image samples from a single image DDPM trained model.

    Args:
        cfg (Config):
            Configuration object.
    """
    # Create sample directory
    sample_directory = create_sample_directory(cfg)

    # Load model
    path = get_model_path(cfg)
    if not os.path.exists(path):
        print(f'No model found at {path}')
        return
    
    # Create denoise model
    diffusion_model = create_diffusion_model(cfg, path)

    # Sample and save images
    if cfg.main_object in mvtectTexture:
        init_timestep = [diffusion_model.num_timesteps-2, diffusion_model.num_timesteps-10]
    else:
        init_timestep = [diffusion_model.num_timesteps-2, diffusion_model.num_timesteps-15]
        if cfg.main_object in ["zipper"]:
            init_timestep = [diffusion_model.num_timesteps-2, diffusion_model.num_timesteps-60]
        elif cfg.main_object in ["pill"]:
            init_timestep = [diffusion_model.num_timesteps-15, diffusion_model.num_timesteps-30]
    
    for i in tqdm(range(0, cfg.sample_count, cfg.batch_size)):
        batch_size   = min(cfg.batch_size, cfg.sample_count - i)
        sample, mask = diffusion_model.sample_image_total(image_size=cfg.sample_size, 
                                                          batch_size=batch_size, 
                                                          batch=batch, init_step=init_timestep)
        output_path  = os.path.join(sample_directory, 'sample_{}_{}_{}_{}.png'.format(cfg.sample_type, i, init_timestep[0],init_timestep[1]))
        save_diffusion_sample(sample, mask=mask, output_path=output_path, debug_save=False)
        

def bat_generate_samples(cfg):
    
    # mvtectTexture, mvtectObject1, mvtectObject2, mvtectObject, mvtectAll
    for main_object in mvtectDebug:

        cfg.main_object     = main_object
        cfg.gpu_id          = get_valid_gpu(main_object, mvtectDebug)
        cfg.device          = f'cuda:{cfg.gpu_id}' 
        cfg.training_target = 'noise' if main_object in ["pill"] else 'x0' 
        cfg.bObject         = True if main_object in mvtectObject else False

        sub_objects  = os.listdir(os.path.join(cfg.image_path, main_object, 'test'))
        for sub_object in sub_objects:

            if sub_object == 'good':
                continue

            cfg.sub_object = sub_object     
            batch = get_image_and_mask(cfg)

            generate_samples(cfg, batch)

def main():
    cfg = BALLOONS_IMAGE_CONFIG
    cfg = parse_cmdline_args_to_config(cfg)

    # dataset config ------------------------------
    cfg.image_size   = [256,256]
    cfg.image_path   = "/raid/zhangss/dataset/ADetection/mvtecAD/"

    # model config ------------------------------
    cfg.model_name           = 'bisenetseg2'   #'nextnet unet nextnetseg_fg nextnetseg_img  bisenetseg bisenetseg2'
    cfg.diffusion_timesteps  = 100
    cfg.training_target      = 'x0'      # 'noise' 'x0'
    cfg.network_depth        = 16

    # train config ------------------------------


    # sample config ------------------------------
    cfg.batch_size     = 8
    cfg.lightning_logs = 'lightning_logs'
    cfg.sample_count   = 256
    cfg.sample_type    = 'fg' if 'fg' in cfg.model_name else 'img'
    cfg.sample_size    = [256,256]
    cfg.output_dir     = 'outputs_eval'

    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        os.environ['CUDA_VISIBLE_DEVICES'] = cfg.available_gpus

    bat_generate_samples(cfg)


if __name__ == '__main__':
    main()
