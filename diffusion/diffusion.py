import numpy as np
import torch
import math
import torch.nn.functional as F
from pytorch_lightning import LightningModule

from common_utils.common import two_tuple, AverageValueMeter, DiceWithLogitsLoss
from common_utils.image import select_mask
from diffusion.diffusion_utils import save_diffusion_sample, to_torch, linear_noise_schedule, cosine_noise_schedule

class BaseDiffusion(LightningModule):
    def __init__(self, channels=3, timesteps=1000,
                 initial_lr=2e-4, training_target='x0', noise_schedule='cosine',
                 auto_sample=False, sample_every_n_steps=1000, sample_size=(32, 32), milestones=[20]):
        """
        Args:
            channels (int):
                The amount of input channels in each image.
            timesteps (int):
                The amount of timesteps used to generate the noising schedule.
            initial_lr (float):
                The initial learning rate for the diffusion training.
            training_target (str):
                The type of parameterization to train the backbone model on.
                Can be either 'x0' or 'noise'.
            noise_schedule (str):
                The type of noise schedule to be used.
                Can be either 'linear' or 'cosine'.
            auto_sample (bool):
                Should the model perform sampling during training.
                If False, the following sampling parameters are ignored.
            sample_every_n_steps (int):
                The amount of global steps (step == training batch) after which the model is
                sampled from.
            sample_size (tuple):
                The spatial dimensions of the sample during auto sampling.
        """
        super().__init__()

        self.step_counter = 0  # Overall step counter used to sample every n global steps
        self.auto_sample  = auto_sample
        self.sample_every_n_steps = sample_every_n_steps
        self.sample_size = sample_size

        self.channels   = channels
        self.initial_lr = initial_lr
        self.milestones = milestones
        self.training_target = training_target.lower()
        assert self.training_target in ['x0', 'noise']

        assert noise_schedule in ['linear', 'cosine']
        if noise_schedule == 'linear':
            betas = linear_noise_schedule(timesteps)
        else:
            betas = cosine_noise_schedule(timesteps)

        self.num_timesteps = int(betas.shape[0])

        alphas          = 1. - betas
        alphas_hat      = np.cumprod(alphas, axis=0)
        alphas_hat_prev = np.append(1., alphas_hat[:-1])

        self.register_buffer('betas',           to_torch(betas))
        self.register_buffer('alphas_hat',      to_torch(alphas_hat))
        self.register_buffer('alphas_hat_prev', to_torch(alphas_hat_prev))
        self.register_buffer('sqrt_alphas_hat', to_torch(np.sqrt(alphas_hat)))
        self.register_buffer('sqrt_one_minus_alphas_hat', to_torch(np.sqrt(1. - alphas_hat)))
        self.register_buffer('log_one_minus_alphas_hat',  to_torch(np.log(1. - alphas_hat)))
        self.register_buffer('sqrt_recip_alphas_hat',     to_torch(np.sqrt(1. / alphas_hat)))
        self.register_buffer('sqrt_recipm1_alphas_hat',   to_torch(np.sqrt(1. / alphas_hat - 1)))
        posterior_variance = betas * (1. - alphas_hat_prev) / (1. - alphas_hat)
        self.register_buffer('posterior_variance',             to_torch(posterior_variance))
        self.register_buffer('posterior_log_variance_clipped', to_torch(np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer('posterior_mean_coef1',           to_torch(betas * np.sqrt(alphas_hat_prev) / (1. - alphas_hat)))
        self.register_buffer('posterior_mean_coef2',           to_torch((1. - alphas_hat_prev) * np.sqrt(alphas) / (1. - alphas_hat)))


        # ------------------------------- loss -------------------------------
        self.loss_fg       = AverageValueMeter()
        self.loss_bg       = AverageValueMeter()
        self.loss_image    = AverageValueMeter()
        self.loss_segfg    = AverageValueMeter()
        self.loss_segimg   = AverageValueMeter()
        self.loss          = AverageValueMeter()
        self.seg_criterion = DiceWithLogitsLoss()

        #------------------------------- other -------------------------------
        

    # ------------------ q sample ---------------#
    def q_posterior(self, x_start, x_t, t):
        posterior_mean     = self.posterior_mean_coef1[t] * x_start + self.posterior_mean_coef2[t] * x_t
        posterior_variance = self.posterior_variance[t]
        posterior_log_variance_clipped = self.posterior_log_variance_clipped[t]
        return posterior_mean, posterior_variance, posterior_log_variance_clipped
    
    def q_sample(self, x_start, t, noise=None):
        """
        Perform forward diffusion (noising) in a single step.
        This method returns x_t, which is x_0 noised for t timesteps.

        Args:
            x_start (torch.Tensor): Represents the original image (x_0).
            t (int): The timestep that measures the amount of noise to add.
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        assert t < self.num_timesteps, f'Timestep t={t} is out of bounds for the current diffusion process.'

        return self.sqrt_alphas_hat[t] * x_start + self.sqrt_one_minus_alphas_hat[t] * noise

    # ------------------ p sample ---------------#
    def predict_start_from_noise(self, x_t, t, noise):
        return self.sqrt_recip_alphas_hat[t] * x_t - self.sqrt_recipm1_alphas_hat[t] * noise
    
    @torch.no_grad()
    def p_mean_variance(self, model, x, t, type, clip_denoised):
        batch_size = x.shape[0]
        t_tensor   = torch.full((batch_size,), t, dtype=torch.int64, device=self.device)

        if self.training_target == 'x0':
            x_recon, mask_recon = model(x, t_tensor, type=type)
        else:
            x_noise, mask_recon = model(x, t_tensor, type=type)
            x_recon = self.predict_start_from_noise(x, t=t, noise=x_noise)

        if clip_denoised:
            x_recon.clamp_(-1., 1.)

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance, mask_recon

    @torch.no_grad()
    def p_sample(self, model, x, t, type='fg', clip_denoised=True):
        model_mean, _, model_log_variance, mask = self.p_mean_variance(model=model, x=x, t=t, type=type,clip_denoised=clip_denoised)
        noise  = torch.randn_like(x) if t > 0 else torch.zeros_like(x)  # no noise when t == 0
        sample = model_mean + noise * (0.5 * model_log_variance).exp()
        return sample, mask
    
    # ------------------ common -----------------#
    def get_init_noise(self, sample_shape, timesteps, gt_image):
        if timesteps == self.num_timesteps:
            img = torch.randn(sample_shape, device=self.device)
        else:
            img = self.q_sample(x_start=gt_image, 
                                t=torch.full((gt_image.shape[0],), timesteps, dtype=torch.int64, device=self.device))
        return img

    # ------------------ cal loss ---------------#
    def cal_loss(self, input_dict, recon_dict, t, weight=None):
        input_x    = input_dict.get('IMG')
        loss       = torch.tensor(0).to(input_x.device)
        batch_size = input_x.shape[0]

        #-------------------------------------------------------------------------------
        # 定义权重
        if weight is None:
            weight = dict({'fg': 1, 'image': 5, 'segfg':1, 'segimg':0.01})

        # 计算前景和背景的loss
        if weight['fg'] > 0:
            loss_fg       = self.cal_region_loss(input_dict, recon_dict, type='fg') * weight['fg']  
            loss          = loss + loss_fg
            self.loss_fg.update(loss_fg.item(), batch_size)
        
        if weight['image'] > 0:
            loss_image    = self.cal_region_loss(input_dict, recon_dict, type='image') * weight['image']
            loss          = loss + loss_image
            self.loss_image.update(loss_image.item(), batch_size)

        if weight['segfg'] > 0:
            loss_segfg    = self.cal_segment_loss(input_dict, recon_dict, t, 'fg') * weight['segfg']
            loss          = loss + loss_segfg
            self.loss_segfg.update(loss_segfg.item(), batch_size)

        if weight['segimg'] > 0:
            loss_segimg   = self.cal_segment_loss(input_dict, recon_dict, t, 'img') * weight['segimg']
            loss          = loss + loss_segimg
            self.loss_segimg.update(loss_segimg.item(), batch_size)

        # 返回loss
        self.loss.update(loss.item(), batch_size)
        return loss
 
    def cal_segment_loss(self, input_dict, recon_dict, t, type):
        mask        = input_dict.get('MASK')
        mask_recon  = recon_dict.get('MASK')
        mask_dilate = input_dict.get('MASK_DILATE')

        # 只考虑<1/10的时间步 否则Noise太大 生成的loss也意义不大
        vaild_rate = 8
        weight     = 1 if t < math.ceil(self.num_timesteps / vaild_rate) else 0.00001

        if type == 'fg':
            loss_seg = self.seg_criterion(mask_recon, mask, mask_dilate)
            loss_seg = loss_seg * weight

        if type == 'img':
            loss_seg = self.seg_criterion(mask_recon, mask)
            loss_seg = loss_seg * weight

        return loss_seg * vaild_rate
    
    def cal_region_loss(self, input_dict, recon_dict, type='fg'):
        
        # 使用膨胀的mask 避免区域太小
        mask             = input_dict.get('MASK_DILATE')
        attention_weight = input_dict.get('ATTENTION')
        inner_mask       = torch.ones_like(mask)
            
        if type == 'fg':
            inner_mask = mask
        elif type == 'bg':
            inner_mask = 1 - mask       

        # cal diffusion loss
        if self.training_target == 'x0': 
            input = input_dict.get('IMG')
            recon = recon_dict.get('IMG') 
        else:
            input = input_dict.get('NOISE')
            recon = recon_dict.get('NOISE')  
        
        # cal region loss
        input = input * inner_mask.float()
        recon = recon * inner_mask.float()
        loss  = F.mse_loss(input.float(), recon.float(), reduction='none')
        loss  = loss * attention_weight
        loss  = loss.sum() / (self.channels * inner_mask.sum())

        return loss
    
    def configure_optimizers(self):
        optim = torch.optim.Adam(self.parameters(), lr=self.initial_lr)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optim, milestones=self.milestones, gamma=0.5, verbose=True)
        return [optim], [scheduler]
    
    def training_epoch_end(self, outputs):
        print('-------------train_epoch_end-------------')
        print('train/loss_fg',    self.loss_fg.avg)
        print('train/loss_bg',    self.loss_bg.avg)
        print('train/loss_image', self.loss_image.avg)
        print('train/loss_segfg', self.loss_segfg.avg)
        print('train/loss_segimg',self.loss_segimg.avg)
        print('train/loss',       self.loss.avg)
        print('-------------train_epoch_end-------------')
        
        self.loss_fg.reset()
        self.loss_bg.reset()
        self.loss_image.reset()
        self.loss_segimg.reset()
        self.loss_segfg.reset()
        self.loss.reset()


class Diffusion(BaseDiffusion):
    def __init__(self, model=None, channels=3, timesteps=1000,
                 initial_lr=2e-4, training_target='x0', noise_schedule='cosine',
                 auto_sample=False, sample_every_n_steps=1000, sample_size=(32, 32), milestones=[20],
                 img_flg=False, fg_flg =False, weight=None,bObject=False):
        """
        Args:
            model (torch.nn.Module):
                The model used to predict noise for reverse diffusion.
            channels (int):
                The amount of input channels in each image.
            timesteps (int):
                The amount of timesteps used to generate the noising schedule.
            initial_lr (float):
                The initial learning rate for the diffusion training.
            training_target (str):
                The type of parameterization to train the backbone model on.
                Can be either 'x0' or 'noise'.
            noise_schedule (str):
                The type of noise schedule to be used.
                Can be either 'linear' or 'cosine'.
            auto_sample (bool):
                Should the model perform sampling during training.
                If False, the following sampling parameters are ignored.
            sample_every_n_steps (int):
                The amount of global steps (step == training batch) after which the model is
                sampled from.
            sample_size (tuple):
                The spatial dimensions of the sample during auto sampling.
        """
        super().__init__(channels=channels, timesteps=timesteps, initial_lr=initial_lr, 
                         training_target=training_target, noise_schedule=noise_schedule, auto_sample=auto_sample, 
                         sample_every_n_steps=sample_every_n_steps, sample_size=sample_size, milestones=milestones)
        
        self.model   = model
        self.weight  = weight
        self.img_flg = img_flg
        self.fg_flg  = fg_flg
        self.bObject = bObject
    
    @torch.no_grad()
    def sample(self, image_size=(32, 32), batch_size=16, CustomInit_Param=None, Painting_param = None, type='fg'):
        """
        Sample an image from noise via the reverse diffusion process.
        Args:
            image_size (int or tuple(int, int)):
                Spatial size of image to sample.
            batch_size (int):
                Amount of images to sample.
            CustomInit_Param (dict):
                A non-default image to start the reverse process from. If this parameter is specified, both image_size
                and batch_size parameters are ignored. This can be used for denoising of partially noised images.
            Painting_param (dict):

        """ 
        
        # step1: get startimg and timesteps
        if CustomInit_Param is not None:
            initial_img = CustomInit_Param.get('Init_IMG').repeat(batch_size, 1, 1, 1)
            timesteps   = CustomInit_Param.get('Init_T')
            img         = self.q_sample(initial_img, timesteps)
        else:
            img         = torch.randn((batch_size, self.channels, image_size[0], image_size[1]), device=self.device) 
            timesteps   = self.num_timesteps

        # step2: get painting image and mask
        if Painting_param is not None:
            gt_keep_img    = Painting_param.get('gt_img')
            gt_mask_dilate = Painting_param.get('gt_mask_dilate')
            gt_keep_mask   = Painting_param.get('gt_mask')
  
        # step3: sample with painting and initial image
        for t in reversed(range(0, timesteps)):

            # painting add noise
            if Painting_param is not None and gt_keep_img is not None and gt_keep_mask is not None and t < timesteps - 1:
                img_orig = self.q_sample(gt_keep_img, t)
            
                # inpainting 
                if Painting_param.get('inpainting') == True:
                    img_keep = (1. - gt_mask_dilate) * img_orig
                    img      = gt_mask_dilate * img + img_keep
                # outpainting
                else:
                    img_keep = gt_mask_dilate * img_orig
                    img      = img_keep + (1. - gt_mask_dilate) * img
            
            # sampling
            img, mask = self.p_sample(self.model, img, t, type=type)
        
        mask = (torch.sigmoid(mask) > 0.5).float() if mask is not None else None
        return img, mask
    
    @torch.no_grad()
    def sample_multi_stage(self, image_size=(32, 32), batch_size=16, CustomInit_Param=None, Painting_param=None):

        if CustomInit_Param is not None:
            timesteps = CustomInit_Param.get('Init_T')
            timesteps = [timesteps, timesteps] if isinstance(timesteps, int) else timesteps
        
        # step1: inpainting的方式,在gt_mask上生成缺陷-----------------------------------------
        if Painting_param is not None:
            Painting_param['inpainting'] = True
        if CustomInit_Param is not None:
            CustomInit_Param['Init_T'] = timesteps[0]
        gen_defect, gen_defect_mask = self.sample(image_size=image_size, batch_size=batch_size,
                                                  CustomInit_Param=CustomInit_Param, Painting_param=Painting_param, type='fg')
        
        # step2: 对生成的gen_defect_mask进行处理和筛选-----------------------------------------
        gen_defect_mask, gen_defect_mask_dialte = select_mask(self.bObject, gen_defect_mask, Painting_param)
        
        # step3: outpainting的方式,在1-gen_defect_mask上生成图像------------------------------
        if Painting_param is not None:
            Painting_param['inpainting']     = False
            Painting_param['gt_img']         = gen_defect
            Painting_param['gt_mask']        = gen_defect_mask
            Painting_param['gt_mask_dilate'] = gen_defect_mask_dialte
        if CustomInit_Param is not None:
            CustomInit_Param['Init_T'] = timesteps[1]
        gen_img, gen_mask = self.sample(image_size=image_size, batch_size=batch_size,
                                        CustomInit_Param=CustomInit_Param, Painting_param=Painting_param, type='img')

        # step4: 合并两个mask---------------------------------------------------------------
        gen_mask = torch.max(gen_defect_mask, gen_mask)
        #gen_mask = gen_defect_mask

        return gen_img, gen_mask
    
    @torch.no_grad()
    def sample_image_total(self, image_size=(32, 32), batch_size=16, batch=None, init_step=None):
        
        gt_mask        = batch.get('MASK')
        gt_image       = batch.get('IMG')
        gt_mask_dilate = batch.get('MASK_DILATE')
        assert len(gt_mask.shape) == 4 and len(gt_image.shape) == 4, 'gt_mask and gt_image must be 4D tensor'
          
        # 如果gt_mask的batch_size不等于1,则选择第一个mask, 并且扩充到4D
        if gt_mask.shape[0] != 1:
            gt_mask        = gt_mask[0:1]
            gt_image       = gt_image[0:1]
            gt_mask_dilate = gt_mask_dilate[0:1]

            if len(gt_mask.shape) == 3:
                gt_mask  = gt_mask.unsqueeze(0)
            
            if len(gt_image.shape) == 3:
                gt_image = gt_image.unsqueeze(0)

            if len(gt_mask_dilate.shape) == 3:
                gt_mask_dilate = gt_mask_dilate.unsqueeze(0)
        
        # 初始化参数
        CustomInit_Param = {'Init_IMG': gt_image, 'Init_T': init_step}
        Painting_param   = {'gt_img': None, 'gt_mask': None, 'gt_mask_dilate':None}
        if self.bObject:
            Painting_param = {'gt_img': gt_image, 'gt_mask': gt_mask, 'gt_mask_dilate':gt_mask_dilate}  
            
        # 生成图像和mask
        gen_img, gen_mask = self.sample_multi_stage(image_size=image_size, batch_size=batch_size, 
                                                    CustomInit_Param=CustomInit_Param, Painting_param=Painting_param)
        return gen_img, gen_mask

    @torch.no_grad()
    def sample_ddim(self, x_T=None, image_size=(32, 32), batch_size=16, sampling_step_size=100):
        """
        Sample from the model, using the DDIM sampling process.
        The DDIM implicit sampling process is determinstic, and will always generate the same output
        if given the same input.

        Args:
            x_T (torch.tensor): The initial noise to start the sampling process from. Can be None.
            image_size (int or tuple(int)): Used as the sample spatial dimensions in case x_T is None.
            batch_size (int): Used as the sample batch size in case x_T is None.
            sampling_step_size (int): The step size between each t in the sampling process. The higher this value is,
                                      the faster the sampling process (as well as lower image quality).
        """
        seq = range(0, self.num_timesteps, sampling_step_size)
        seq_next = [-1] + list(seq[:-1])

        if x_T is None:
            image_size = two_tuple(image_size)
            sample_shape = (batch_size, self.channels, image_size[0], image_size[1])
            x_t = torch.randn(sample_shape, device=self.device)
        else:
            batch_size = x_T.shape[0] if len(x_T.shape) == 4 else 1
            x_t = x_T

        zipped_reversed_seq = list(zip(reversed(seq), reversed(seq_next)))
        for t, t_next in zipped_reversed_seq:
            t_tensor = torch.full((batch_size,), t, dtype=torch.int64, device=self.device)
            e_t = self.model(x_t, t_tensor)

            predicted_x0 = (x_t - self.sqrt_one_minus_alphas_hat[t] * e_t) / self.sqrt_alphas_hat[t]
            if t > 0:
                direction_to_x_t = self.sqrt_one_minus_alphas_hat[t_next] * e_t
                x_t = self.sqrt_alphas_hat[t_next] * predicted_x0 + direction_to_x_t
            else:
                x_t = predicted_x0

        return x_t

    def forward(self, x, type, *args, **kwargs):
        img        = x.get('IMG')
        batch_size = img.shape[0]

        # Sample t uniformly
        t = np.random.randint(0, self.num_timesteps)

        # Generate white noise
        noise = torch.randn_like(img)

        # Produce x_t (noisy version of input after t noising steps)
        x_noisy = self.q_sample(x_start=img, t=t, noise=noise)

        # Attempt tlo reconstruct white noise that was used in forward process
        t_tensor = torch.full((batch_size, ), t, dtype=torch.int64, device=self.device)
        
        # Calculate loss
        if self.training_target == 'x0':
            x0_recon,    mask_recon = self.model(x_noisy, t_tensor, type=type)
            noise_recon = None
        else:
            noise_recon, mask_recon = self.model(x_noisy, t_tensor, type=type)
            x0_recon = None

        input_dict = {'IMG': img,      'NOISE': noise,       'MASK': x.get('MASK'), 'MASK_DILATE':x.get('MASK_DILATE'), 'ATTENTION': x.get('ATTENTION')}
        recon_dict = {'IMG': x0_recon, 'NOISE': noise_recon, 'MASK': mask_recon}

        weight          = self.weight.copy()
        weight['fg']    = 0 if type == 'img' else weight['fg']
        weight['image'] = 0 if type == 'fg'  else weight['image']

        loss = self.cal_loss(input_dict, recon_dict, t, self.weight)
        return loss

    def log_images(self, batch):
        
        # sample images
        if self.auto_sample and self.step_counter % self.sample_every_n_steps == 0 and self.step_counter > 0:
            str_step_counter = str(self.step_counter).zfill(6)
            
            if self.fg_flg:
                sample, mask = self.sample(image_size=self.sample_size, batch_size=4, CustomInit_Param=None, Painting_param = None, type='fg')
                output_path  = f'{self.logger.log_dir}/sample_fg_{str_step_counter}.png'
                save_diffusion_sample(sample, mask=mask, output_path=output_path, debug_save=True)

            if self.img_flg:
                sample, mask = self.sample(image_size=self.sample_size, batch_size=4, CustomInit_Param=None, Painting_param = None, type='img')
                output_path  = f'{self.logger.log_dir}/sample_img_{str_step_counter}.png'
                save_diffusion_sample(sample, mask=mask, output_path=output_path, debug_save=True)

            if self.step_counter % (2 * self.sample_every_n_steps) == 0 and self.fg_flg and self.img_flg:
                init_timestep = [self.num_timesteps-5, self.num_timesteps-15]
                sample, mask  = self.sample_image_total(image_size=self.sample_size, batch_size=4, batch=batch, init_step=init_timestep)
                output_path   = f'{self.logger.log_dir}/sample_sample_{str_step_counter}.png'
                save_diffusion_sample(sample, mask=mask, output_path=output_path, debug_save=True)

        # save input images
        if self.step_counter == 0:
            str_step_counter = str(self.step_counter).zfill(6)
            input_img  = batch.get('IMG')
            input_mask = batch.get('MASK')

            output_path = f'{self.logger.log_dir}/input_img_mask_{str_step_counter}.png'
            save_diffusion_sample(input_img, mask=input_mask, output_path=output_path, debug_save=True)

            mask_dilate = batch.get('MASK_DILATE')
            img_dilate  = input_img * mask_dilate
            output_path = f'{self.logger.log_dir}/input_img_dilate_{str_step_counter}.png'
            save_diffusion_sample(img_dilate, mask=None, output_path=output_path, debug_save=True)
    
    def training_step(self, batch, batch_idx):
        # log image to disk  -------------------
        self.log_images(batch)
        
        # forward  -----------------------------
        loss_fg = loss_img = 0
        if self.fg_flg:  
            loss_fg  = self.forward(batch, type='fg')  
        
        if self.img_flg:  
            loss_img  = self.forward(batch, type='img')
        
        loss = loss_fg + loss_img

        # log to log -----------------------------
        self.log('train_loss', loss)
        self.step_counter += 1
        return loss

    def configure_optimizers(self):
        optim = torch.optim.Adam(self.parameters(), lr=self.initial_lr)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optim, milestones=self.milestones, gamma=0.25, verbose=True)
        return [optim], [scheduler]

