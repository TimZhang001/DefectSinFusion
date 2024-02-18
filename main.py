import os

import pytorch_lightning as pl
from torch.utils.data import DataLoader

from common_utils.image import imread
from common_utils.video import read_frames_from_dir
from config import *
from datasets.cropset import CropSet
from datasets.frameset import FrameSet
from datasets.interpolation_frameset import TemporalInterpolationFrameSet
from diffusion.conditional_diffusion import ConditionalDiffusion
from diffusion.diffusion import Diffusion
from models.nextnet import NextNet
from models.unet import Unet


mvtectTexture1 = ["carpet", "grid"] #, 
mvtectTexture2 = ["leather", "tile", "wood"] #, 
mvtectTexture  = mvtectTexture1 + mvtectTexture2
mvtectObject1  = ["bottle", "cable", "cable", "metal_nut", "hazelnut"] #
mvtectObject2  = ["pill", "screw", "toothbrush", "transistor", "zipper"]  #, 
mvtectObject   = mvtectObject1 + mvtectObject2 
mvtectAll      = mvtectTexture + mvtectObject 
mvtectDebug    = ["hazelnut"]


def bat_train_image_diffusion(cfg):
    
    for main_object in mvtectDebug:
        cfg.image_path  = "/raid/zhangss/dataset/ADetection/mvtecAD/"
        cfg.model_name  = 'nextnet'
        cfg.batch_size  = 1
        cfg.main_object = main_object
        cfg.diffusion_timesteps = 250
        cfg.initial_lr  = cfg.initial_lr / cfg.batch_size
        cfg.sample_every_n_steps = cfg.sample_every_n_steps / cfg.batch_size

        if main_object in mvtectTexture:
            cfg.gpu_id = 4
        elif main_object in mvtectObject1:
            cfg.gpu_id = 5
        elif main_object in mvtectObject2:
            cfg.gpu_id = 6
        elif main_object in mvtectDebug:
            cfg.gpu_id = 1

        target_path     = os.path.join(cfg.image_path, main_object, 'test')
        sub_objects     = os.listdir(target_path)

        for sub_object in sub_objects:

            if sub_object == 'good':
                continue

            cfg.sub_object = sub_object
            image = imread(f'{target_path}/{sub_object}/000.png', imagesize=256)

            train_image_diffusion(cfg, image)


def train_image_diffusion(cfg, image=None):
    """
    Train a diffusion model on a single image.
    Args:
        cfg (Config): Configuration object.
    """
    # Training hyperparameters 样本image_num(5000个), 
    # epcho_step = image_num/batch_size, 
    # epcho_num  = training_steps/epcho_step = training_steps*batch_size/image_num  
    training_steps = 50_000 
    training_steps = training_steps / cfg.batch_size

    # Create training datasets and data loaders
    crop_size     = int(min(image[0].shape[-2:]) * 0.95) #0.95
    train_dataset = CropSet(image=image, crop_size=crop_size, use_flip=False)
    train_loader  = DataLoader(train_dataset, batch_size=cfg.batch_size, num_workers=4, shuffle=True)

    # Create denoise model
    if cfg.model_name == 'nextnet':
        model = NextNet(in_channels=3, filters_per_layer=cfg.network_filters, depth=cfg.network_depth)
    elif cfg.model_name == 'unet':
        model = Unet(dim=64, channels=3, dim_mults=(1, 2, 4))
    else:
        raise Exception(f'Unknown model: {cfg.model_name}')
    
    # Create diffusion model
    diffusion = Diffusion(model, 
                          training_target='x0', 
                          timesteps=cfg.diffusion_timesteps,
                          initial_lr=cfg.initial_lr,
                          sample_every_n_steps=cfg.sample_every_n_steps,
                          auto_sample=True, sample_size=image[0].shape[-2:]) # noise x0

    model_callbacks = [pl.callbacks.ModelSummary(max_depth=3)]
    model_callbacks.append(pl.callbacks.ModelCheckpoint(filename='single-level-{step}', save_last=True,
                           save_top_k=3, monitor='train_loss', mode='min'))

    tb_logger = pl.loggers.TensorBoardLogger(os.path.join("lightning_logs", cfg.model_name), name=cfg.main_object, version=cfg.sub_object)
    trainer = pl.Trainer(max_steps=training_steps,
                         gpus=[cfg.gpu_id],  # [0, 1, 2, 3]
                         auto_select_gpus=False,
                         logger=tb_logger, 
                         log_every_n_steps=10,
                         callbacks=model_callbacks)

    # Train model
    trainer.fit(diffusion, train_loader)


def train_video_predictor(cfg):
    """
    Train a DDPM frame Predictor model on a single video.
    Args:
        cfg (Config): Configuration object.
    """
    # Training hyperparameters
    training_steps = 200_000

    # Create training datasets and data loaders
    frames = read_frames_from_dir(f'./images/video/{cfg.image_name}')
    crop_size = (int(frames[0].shape[-2] * 0.95), int(frames[0].shape[-1] * 0.95))
    train_dataset = FrameSet(frames=frames, crop_size=crop_size)
    train_loader = DataLoader(train_dataset, batch_size=1, num_workers=4, shuffle=True)

    # Create model
    model = NextNet(in_channels=6, filters_per_layer=cfg.network_filters, depth=cfg.network_depth, frame_conditioned=True)
    diffusion = ConditionalDiffusion(model, training_target='noise', noise_schedule='cosine',
                                     timesteps=cfg.diffusion_timesteps)

    model_callbacks = [pl.callbacks.ModelSummary(max_depth=-1),
                       pl.callbacks.ModelCheckpoint(filename='single-level-{step}', save_last=True,
                                                    save_top_k=3, monitor='train_loss', mode='min')]

    tb_logger = pl.loggers.TensorBoardLogger("lightning_logs/", name=cfg.image_name, version=cfg.run_name + '_predictor')
    trainer = pl.Trainer(max_steps=training_steps,
                         gpus=1, auto_select_gpus=True,
                         logger=tb_logger, log_every_n_steps=10,
                         callbacks=model_callbacks)

    # Train model
    trainer.fit(diffusion, train_loader)


def train_video_projector(cfg):
    """
    Train a DDPM frame Projector model on a single video.
    Args:
        cfg (Config): Configuration object.
    """
    # Training hyperparameters
    training_steps = 100_000

    # Create training datasets and data loaders
    frames = read_frames_from_dir(f'./images/video/{cfg.image_name}')
    crop_size = int(min(frames[0].shape[-2:]) * 0.95)
    train_dataset = CropSet(image=frames, crop_size=crop_size, use_flip=False)
    train_loader = DataLoader(train_dataset, batch_size=1, num_workers=4, shuffle=True)

    # Create model
    model = NextNet(in_channels=3, filters_per_layer=cfg.network_filters, depth=cfg.network_depth)
    diffusion = Diffusion(model, training_target='noise', noise_schedule='cosine', timesteps=cfg.diffusion_timesteps)

    model_callbacks = [pl.callbacks.ModelSummary(max_depth=-1),
                       pl.callbacks.ModelCheckpoint(filename='single-level-{step}', save_last=True,
                                                    save_top_k=3, monitor='train_loss', mode='min')]

    tb_logger = pl.loggers.TensorBoardLogger("lightning_logs/", name=cfg.image_name, version=cfg.run_name + '_projector')
    trainer = pl.Trainer(max_steps=training_steps,
                         gpus=1, auto_select_gpus=True,
                         logger=tb_logger, log_every_n_steps=10,
                         callbacks=model_callbacks)

    # Train model
    trainer.fit(diffusion, train_loader)


def train_video_interpolator(cfg):
    """
    Train a DDPM frame interpolator model on a single video.
    Args:
        cfg (Config): Configuration object.
    """
    # Training hyperparameters
    training_steps = 50_000

    # Create training datasets and data loaders
    frames = read_frames_from_dir(f'./images/video/{cfg.image_name}')
    crop_size = int(min(frames[0].shape[-2:]) * 0.95)
    train_dataset = TemporalInterpolationFrameSet(frames=frames, crop_size=crop_size)
    train_loader = DataLoader(train_dataset, batch_size=1, num_workers=4, shuffle=True)

    # Create model
    model = NextNet(in_channels=9, filters_per_layer=cfg.network_filters, depth=cfg.network_depth)
    diffusion = ConditionalDiffusion(model, training_target='x0', timesteps=cfg.diffusion_timesteps)

    model_callbacks = [pl.callbacks.ModelSummary(max_depth=-1),
                       pl.callbacks.ModelCheckpoint(filename='single-level-{step}', save_last=True,
                                                    save_top_k=3, monitor='train_loss', mode='min')]

    tb_logger = pl.loggers.TensorBoardLogger("lightning_logs/", name=cfg.image_name, version=cfg.run_name + '_interpolator')
    trainer = pl.Trainer(max_steps=training_steps,
                         gpus=1, auto_select_gpus=True,
                         logger=tb_logger, log_every_n_steps=10,
                         callbacks=model_callbacks)

    # Train model
    trainer.fit(diffusion, train_loader)


def main():
    cfg = BALLOONS_IMAGE_CONFIG
    cfg = parse_cmdline_args_to_config(cfg)
    cfg.task = 'image'
    cfg.image_name = 'capsule_scratch.png'
    cfg.run_name = 'unet_64_1_2_4'

    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        os.environ['CUDA_VISIBLE_DEVICES'] = cfg.available_gpus

    log_config(cfg)

    if cfg.task == 'video':
        train_video_predictor(cfg)
        train_video_projector(cfg)
    elif cfg.task == 'video_interp':
        train_video_interpolator(cfg)
        train_video_projector(cfg)
    elif cfg.task == 'image':
        #train_image_diffusion(cfg)
        bat_train_image_diffusion(cfg)
    else:
        raise Exception(f'Unknown task: {cfg.task}')

if __name__ == '__main__':
    main()
