import os

import pytorch_lightning as pl
from torch.utils.data import DataLoader

from config import *
from datasets.cropset import CropSetMvtec
from datasets.cropset import mvtectTexture, mvtectTexture1, mvtectTexture2, mvtectObject1, mvtectObject2, mvtectObject, mvtectAll, get_valid_gpu

from models.denoise_model import create_diffusion_model

mvtectDebug = [""]

def bat_train_image_diffusion(cfg):
    '''
        Training hyperparameters 样本image_num(5000个), 
        epcho_step = image_num/batch_size, 
        epcho_num  = training_steps/epcho_step = training_steps*batch_size/image_num  
    '''
    # mvtectTexture, mvtectObject1, mvtectObject2, mvtectObject, mvtectAll mvtectDebug
    for main_object in mvtectObject2:
        cfg.main_object     = main_object
        cfg.training_target = 'x0' #if main_object in mvtectTexture else 'noise'
        cfg.crop_rate       = 0.90 if main_object in mvtectTexture else 0.95
        cfg.bObject         = True if main_object in mvtectObject else False
        cfg.gpu_id          = get_valid_gpu(main_object, mvtectDebug)
        cfg.device          = f'cuda:{cfg.gpu_id}' 

        sub_objects = os.listdir(os.path.join(cfg.image_path, main_object, 'test'))
        for sub_object in sub_objects:

            if sub_object == 'good':
                continue

            cfg.sub_object = sub_object
            train_image_diffusion(cfg)


def train_image_diffusion(cfg):
    """
    Train a diffusion model on a single image.
    Args:
        cfg (Config): Configuration object.
    """

    # Create training datasets and data loaders
    train_dataset  = CropSetMvtec(root_path=cfg.image_path, 
                                  image_size=cfg.image_size,   use_flip=cfg.use_flip, crop_rate=cfg.crop_rate, 
                                  main_object=cfg.main_object, sub_object=cfg.sub_object,  b_single = cfg.b_single,
                                  dataset_size=cfg.dataset_size, device=cfg.device)
    train_loader   = DataLoader(train_dataset, batch_size=cfg.batch_size, num_workers=4, shuffle=True)

    # Create denoise model
    diffusion      = create_diffusion_model(cfg)
    
    log_config(cfg)
    model_callbacks = [pl.callbacks.ModelSummary(max_depth=3)]
    model_callbacks.append(pl.callbacks.ModelCheckpoint(filename='single-level-{step}', save_last=True,
                           save_top_k=3, monitor='train_loss', mode='min'))

    tb_logger = pl.loggers.TensorBoardLogger(os.path.join(cfg.lightning_logs, cfg.model_name, cfg.training_target), 
                                             name=cfg.main_object, version=cfg.sub_object)
    trainer = pl.Trainer(max_steps=cfg.training_steps,
                         gpus=[cfg.gpu_id],  # [0, 1, 2, 3]
                         auto_select_gpus=False,
                         logger=tb_logger, 
                         log_every_n_steps=10,
                         callbacks=model_callbacks)

    # Train model
    trainer.fit(diffusion, train_loader)


def main():
    cfg = BALLOONS_IMAGE_CONFIG
    cfg = parse_cmdline_args_to_config(cfg)

    # dataset config ------------------------------
    cfg.image_size   = [256,256]
    cfg.crop_rate    = 0.90
    cfg.use_flip     = False
    cfg.b_single     = True
    cfg.image_path   = "/raid/zhangss/dataset/ADetection/mvtecAD/"

    # model config ------------------------------
    cfg.model_name           = 'bisenetseg2'   #'nextnet unet nextnetseg_fg nextnetseg_img  bisenetseg bisenetseg2'
    cfg.diffusion_timesteps  = 100
    cfg.training_target      = 'x0'      # 'noise' 'x0'
    cfg.network_depth        = 16

    # train config ------------------------------
    cfg.batch_size           = 2
    cfg.dataset_size         = 1000 
    cfg.training_steps       = 15_000 if 'fg' in cfg.model_name else 40_000
    cfg.training_steps       = cfg.training_steps / cfg.batch_size
    cfg.total_epochs         = cfg.training_steps / (cfg.dataset_size / cfg.batch_size)
    cfg.milestones           = [int(cfg.total_epochs * 0.5), int(cfg.total_epochs * 0.75)]
    cfg.initial_lr           = cfg.initial_lr / cfg.batch_size
    cfg.sample_every_n_steps = cfg.sample_every_n_steps / cfg.batch_size
    cfg.lightning_logs       = 'lightning_logs0'

    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        os.environ['CUDA_VISIBLE_DEVICES'] = cfg.available_gpus

    bat_train_image_diffusion(cfg)

if __name__ == '__main__':
    main()
