# Copyright (c) Facebook, Inc. and its affiliates.
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import cv2

import torch
import torch.nn as nn
from torchvision import transforms as pth_transforms
import models.dinov1.vision_transformer as vits


def get_dino_models(device):
    
    # build model
    patch_size = 8
    arch       = 'vit_small'
    model = vits.__dict__[arch](patch_size=patch_size, num_classes=0)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    model.to(device)

    # load checkpoint
    url        = "dino_deitsmall8_300ep_pretrain/dino_deitsmall8_300ep_pretrain.pth"  # model used for visualizations in our paper
    state_dict = torch.hub.load_state_dict_from_url(url="https://dl.fbaipublicfiles.com/dino/" + url)
    model.load_state_dict(state_dict, strict=True)
    
    return model

def get_attention_map(model, img, image_size, device):

    patch_size = 8

    # get transform
    transform = pth_transforms.Compose([
        pth_transforms.Resize(image_size),
        pth_transforms.ToTensor(),
        pth_transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    # transform image
    # 如果是numpy array，需要转换成PIL Image
    img = pth_transforms.ToPILImage()(img)
    img = transform(img)

    # make the image divisible by the patch size
    w, h = img.shape[1] - img.shape[1] % patch_size, img.shape[2] - img.shape[2] % patch_size
    img  = img[:, :w, :h].unsqueeze(0)

    w_featmap = img.shape[-2] // patch_size
    h_featmap = img.shape[-1] // patch_size

    attentions = model.get_last_selfattention(img.to(device))
    nh         = attentions.shape[1] # number of head
    attentions = attentions[0, :, 0, 1:].reshape(nh, -1) # we keep only the output patch attention

    attentions     = torch.mean(attentions.reshape(nh, w_featmap, h_featmap), dim=0)
    attentions_ave = nn.functional.interpolate(attentions.unsqueeze(0).unsqueeze(0), scale_factor=patch_size, mode="nearest")
    attentions_ave = attentions_ave.squeeze().squeeze().cpu().numpy()
    
    # smooth attention map
    sigma             = 15
    attentions_smooth = cv2.GaussianBlur(attentions_ave, (sigma, sigma), 0)

    # scale to 0-1 to 0.25 - 1
    attentions_smooth = (attentions_smooth - attentions_smooth.min()) / (attentions_smooth.max() - attentions_smooth.min())
    attentions_smooth = attentions_smooth * 0.25 + 0.75

    return attentions_smooth

