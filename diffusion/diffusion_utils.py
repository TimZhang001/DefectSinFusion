import os

import numpy as np
import torch
from PIL import Image


def cosine_noise_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, a_min=0, a_max=0.999)


def linear_noise_schedule(timesteps):
    """
    linear noise schedule.
    as proposed in https://arxiv.org/abs/2006.11239
    """
    scale = 1000 / timesteps
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return np.linspace(beta_start, beta_end, timesteps, dtype=np.float64)


def uniform(timesteps):
    """
    Uniform noise schedule. Used in some experiments. Currently unused.
    """
    return np.ones(timesteps) * 1/timesteps


def custom_noise_schedule(timesteps, p):
    """
    Noise schedule as proposed in https://arxiv.org/abs/2206.00364
    """
    scale = 1000 / timesteps
    beta_min = scale * 0.0001
    beta_max = 1
    betas = [beta_max]
    for i in range(1, timesteps):
        beta_i = (beta_max ** (1/p) + (i/(timesteps-1))*(beta_min**(1/p)-beta_max**(1/p)))**p
        betas.append(beta_i)
    return np.clip(betas[::-1], a_min=0, a_max=0.999)


def save_diffusion_sample(sample, mask = None, output_path=None, debug_save = False, wandb_logger=None):
    """
    Normalizes the image which was sampled from a diffusion model and saves it to an output file.

    Args:
        sample (Torch.tensor): A tensor containing the sample (or a batch of samples) to be saved.
        output_path (string): The output path to save the image in.
    """
    assert output_path is not None or wandb_logger is not None, 'You must either supply an output path to save the images'
    sample = (sample.clamp(-1, 1) + 1) / 2
    sample = (sample * 255).type(torch.uint8).moveaxis(1, 3).cpu().numpy()

    if mask is not None:
        mask = torch.repeat_interleave(mask, 3, dim=1)
        mask = (mask * 255).type(torch.uint8).moveaxis(1, 3).cpu().numpy()

    if output_path:
        if debug_save:
            sample = np.concatenate(sample, axis=1)       
            if mask is not None:
                mask   = np.concatenate(mask, axis=1)
                sample = np.concatenate((sample, mask), axis=0)
            Image.fromarray(sample).save(output_path)
        else:
            # Handle batch of samples
            for i in range(sample.shape[0]):
                dirname, fpath = os.path.split(output_path)
                file_name, file_extension = os.path.splitext(fpath)
                current_sample_output_path = os.path.join(dirname, f'{file_name}_{i}_{file_extension}')
                Image.fromarray(sample[i]).save(current_sample_output_path)

                if mask is not None:
                    current_mask_output_path = os.path.join(dirname, f'{file_name}_{i}_mask_{file_extension}')
                    Image.fromarray(mask[i]).save(current_mask_output_path)

    if wandb_logger is not None:
        wandb_logger.log_image(key="samples", images=list(sample))


def to_torch(tensor):
    return torch.tensor(tensor, dtype=torch.float32)
