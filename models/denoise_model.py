from models.nextnet import NextNet, NextNetSeg
from models.unet import Unet
from models.bisenet import BiseNetSeg, BiseNetSeg2
from diffusion.diffusion import Diffusion

def create_diffusion_model(cfg, load_from_checkpoint=None):
    
    # 单个分支的diffusion模型
    if cfg.model_name == 'nextnet':
        model = NextNet(in_channels=3, filters_per_layer=cfg.network_filters, depth=cfg.network_depth)
    elif cfg.model_name == 'unet':
        model = Unet(dim=cfg.network_filters, channels=3, dim_mults=(1, 2, 4))
    # 单个分支+mask分割的diffusion模型
    elif cfg.model_name == 'nextnetseg_fg':
        model = NextNetSeg(in_channels=3, dim=cfg.network_filters, depth=int(cfg.network_depth/2))
    elif cfg.model_name == 'nextnetseg_img':
        model = NextNetSeg(in_channels=3, dim=cfg.network_filters, depth=cfg.network_depth)
    # 双分支+mask分割的diffusion模型1
    elif cfg.model_name == 'bisenetseg':
        model = BiseNetSeg(in_channels=3, dim=cfg.network_filters, depth=int(cfg.network_depth/2)-2)
    # 双分支+mask分割的diffusion模型2
    elif cfg.model_name == 'bisenetseg2':
        model = BiseNetSeg2(in_channels=3, dim=cfg.network_filters, depth=int(cfg.network_depth/2))
    else:
        raise Exception(f'Unknown model: {cfg.model_name}')
    
    if cfg.model_name == 'nextnet' or cfg.model_name == 'unet':
        cfg.fg_flg  = False
        cfg.img_flg = True
        cfg.weight  = dict({'fg': 0, 'image': 5, 'segfg':0, 'segimg':0})
    elif cfg.model_name == 'nextnetseg_fg':
        cfg.fg_flg  = True
        cfg.img_flg = False
        cfg.weight  = dict({'fg': 5, 'image': 0, 'segfg':1, 'segimg':0.01})
    elif cfg.model_name == 'nextnetseg_img':
        cfg.fg_flg  = False
        cfg.img_flg = True
        cfg.weight  = dict({'fg': 0, 'image': 5, 'segfg':1, 'segimg':0.01})
    # -------------------------- 不同分支的权重 --------------------------
    elif cfg.model_name == 'bisenetseg' or cfg.model_name == 'bisenetseg2':
        cfg.fg_flg  = True
        cfg.img_flg = True
        cfg.weight  = dict({'fg': 5, 'image': 5, 'segfg':1, 'segimg':0.01})
    
    if load_from_checkpoint is None:
        diffusion = Diffusion(model, 
                              training_target=cfg.training_target, 
                              timesteps=cfg.diffusion_timesteps,
                              initial_lr=cfg.initial_lr,
                              sample_every_n_steps=cfg.sample_every_n_steps,
                              auto_sample=True, sample_size=cfg.image_size,
                              milestones=cfg.milestones,
                              img_flg=cfg.img_flg, fg_flg=cfg.fg_flg, weight=cfg.weight,
                              bObject=cfg.bObject) # noise x0
    else:
        diffusion = Diffusion.load_from_checkpoint(load_from_checkpoint,
                                                   model=model,
                                                   training_target=cfg.training_target, 
                                                   timesteps=cfg.diffusion_timesteps,
                                                   sample_size=cfg.image_size,
                                                   img_flg=cfg.img_flg, fg_flg=cfg.fg_flg, 
                                                   weight=cfg.weight, bObject=cfg.bObject).to(cfg.device) #linear cosine

    return diffusion