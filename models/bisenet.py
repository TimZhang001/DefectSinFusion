import math
import torch
import torch.nn as nn
from models.modules import ConvNextBlock, SinusoidalPosEmb, Residual, PreNorm, LinearAttention, Attention, Upsample, Downsample
from common_utils.resize_right import resize
from models.nextnet import NextNet, NextNetSeg

# -------------参考biSeNet设计的DiffusionBiSeNet-----------------

# --------------------------------------------------------------
class BiseNet(nn.Module):
    def __init__(self, in_channels=3, dim=64, depth=8):
        super(BiseNet, self).__init__()
        
        # detail branch
        self.local_net  = NextNet(in_channels=in_channels, dim=dim, depth=depth)
        
        # Global branch
        self.global_net = NextNet(in_channels=in_channels, dim=dim, depth=depth*2)
        #self.global_net = GlobalUnet(dim=dim, dim_mults=(1, 2, 4, 8), in_channels=dim)
    
    def forward(self, x, t, type='fg'):

        # denoise branch
        if type == 'fg':       
            gen_img   = self.local_net(x, t)
        elif type == 'img':
            gen_img   = self.global_net(x, t)
        else:
            raise ValueError('type must be fg or img')
        
        return gen_img, None
    

class BiseNetSeg2(nn.Module):
    def __init__(self, in_channels=3, dim=64, depth=8):
        super(BiseNetSeg2, self).__init__()
            
        # detail branch
        self.local_net  = NextNetSeg(in_channels=in_channels, dim=dim, depth=depth)
        
        # Global branch
        self.global_net = NextNetSeg(in_channels=in_channels, dim=dim, depth=depth*2)
 
    def forward(self, x, t, type='fg'):

        # denoise branch
        if type == 'fg':      
            gen_img, gen_mask = self.local_net(x, t, type)
        elif type == 'img':
            gen_img, gen_mask = self.global_net(x, t, type)
        else:
            raise ValueError('type must be fg or img')
        
        return gen_img, gen_mask

class BiseNetSeg(nn.Module):
    def __init__(self, in_channels=3, dim=32, depth=6):
        super(BiseNetSeg, self).__init__()
        
        # basic backbone
        self.backbone = nn.ModuleList([])
        self.backbone.append(ConvNextBlock(in_channels, dim, emb_dim=dim, norm=False))
        self.backbone.append(ConvNextBlock(dim,         dim, emb_dim=dim, norm=True))
        self.backbone.append(ConvNextBlock(dim,         dim, emb_dim=dim, norm=True))
        self.backbone.append(ConvNextBlock(dim,         dim, emb_dim=dim, norm=True))
        
        # detail branch
        self.local_net  = NextNetSeg(in_channels=dim, dim=dim, depth=depth, with_emb=False)
        
        # Global branch
        self.global_net = NextNetSeg(in_channels=dim, dim=dim, depth=depth*2, with_emb=False)
        
        # Encoder for positional embedding of timestep
        self.time_encoder = nn.Sequential(SinusoidalPosEmb(dim),
                                          nn.Linear(dim, dim * 4),
                                          nn.GELU(),
                                          nn.Linear(dim * 4, dim))

    
    def forward(self, x, t, type='fg'):

        # Encode timestep
        time_embedding = self.time_encoder(t)  
        
        # backbone feature extraction
        for layer in self.backbone[0: 4]:
            x = layer(x, time_embedding)

        # denoise branch
        if type == 'fg':         
            gen_img, gen_mask = self.local_net(x, time_embedding)
        elif type == 'img':
            gen_img, gen_mask = self.global_net(x, time_embedding)
        else:
            raise ValueError('type must be fg or img')
        
        return gen_img, gen_mask


if __name__ == '__main__':
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = '5'
    input = torch.rand(4, 3, 256, 256).cuda()
    model = BiseNet().cuda()
    model.eval()
    print(model)
    output = model(input)
    print('BiseNet', output.size())

