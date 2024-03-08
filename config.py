import argparse
import sys
import os

class Config:
    # Constant configuration options
    project_name = 'SinFusion'

    # Deployment configuration options
    available_gpus = '0,1,2,3,4,5,6,7'    # list of available gpus (in CUDA_VISIBLE_DEVICES format)

    # Diffusion configuration options
    diffusion_timesteps = 100
    sample_every_n_steps = 1000

    # Backbone model and dataset configuration options
    network_filters = 64    # Amount of filters in backbone network conv layers
    network_depth   = 16

    # Data related configuration
    image_name = '000.png'

    # Optimization configuration options
    initial_lr = 0.0001
    milestones = [20]

    # Sampling configuration options
    output_dir   = 'outputs'
    sample_count = 1

    # dataset config ------------------------------
    image_size   = [256,256]
    crop_rate    = 0.90
    use_flip     = False
    b_single     = True
    image_path   = "/raid/zhangss/dataset/ADetection/mvtecAD/"

    # model config ------------------------------
    model_name           = 'bisenetseg'   #'nextnet unet nextnetseg_fg nextnetseg_img  bisenetseg bisenetseg2'
    training_target      = 'x0'      # 'noise' 'x0'

    # train config ------------------------------
    batch_size           = 2
    dataset_size         = 1000 
    training_steps       = 40_000 
    training_steps       = training_steps / batch_size
    total_epochs         = training_steps / (dataset_size / batch_size)
    milestones           = [int(total_epochs * 0.5), int(total_epochs * 0.75)]
    initial_lr           = initial_lr / batch_size
    sample_every_n_steps = sample_every_n_steps / batch_size
    lightning_logs       = 'lightning_logs'

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def log_config(cfg):
    for k in dir(cfg):
        if k[:1] != '_':
            print(f'{k}={getattr(cfg, k)}')

    tmp_object = cfg.main_object + "_noise" if cfg.main_object in ['pill'] else cfg.main_object
    save_path  = os.path.join(cfg.lightning_logs, cfg.model_name, tmp_object, cfg.sub_object)
    save_name  = 'config.txt'
    os.makedirs(save_path, exist_ok=True)
    with open(os.path.join(save_path, save_name), 'w') as f:
        for k in dir(cfg):
            if k[:1] != '_':
                f.write(f'{k}={getattr(cfg, k)}\n')

def _tuple_of_ints(s):
    s = s.replace('(', '').replace(')', '')
    mapped_int = map(int, s.split(','))
    return tuple(mapped_int)


def parse_cmdline_args_to_config(cfg):
    parser = argparse.ArgumentParser(description='Command line configuration')

    # General and training-only configuration arguments
    parser.add_argument('--run_name', type=str, help='A name for the current training run')
    parser.add_argument('--image_name', type=str, help='The image to train the model on')
    parser.add_argument('--diffusion_timesteps', type=int, help='Amount of diffusion timesteps to perform per level')
    parser.add_argument('--network_depth', type=int, help='Depth of the backbone network (amount of blocks)')
    parser.add_argument('--network_filters', type=int,
                        help='Amount of filters per convolutional level in the backbone networks')
    parser.add_argument('--available_gpus', type=str, help='The gpu indexes to run on, in CUDA format (0,1,2...)')
    parser.add_argument('--initial_lr', type=float, help='Initial value of LR')

    # Sampling arguments
    parser.add_argument('--output_dir', type=str, help='The directory to save the generated images/videos to')
    parser.add_argument('--sample_count', type=int, help='Amount of samples to generate')
    parser.add_argument('--sample_size', type=_tuple_of_ints, help='Spatial size of samples to generate. '
                                                                   'Defines the frame size in case of video, '
                                                                   'or image size in case of image.')

    args = parser.parse_known_args(sys.argv[1:])

    # Override cfg attribute values with supplied cmdline args
    for k, v in vars(args[0]).items():
        if v is not None:
            setattr(cfg, k, v)

    return cfg


# Pre-made configurations

### Configurations for diverse generation, retargeting, from sketch/edit, etc ###
BALLOONS_IMAGE_CONFIG = Config(image_name='000.png')
