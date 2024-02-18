import math
import torch
import torch.nn as nn
from models.modules import ConvNextBlock, SinusoidalPosEmb, Residual, PreNorm, LinearAttention, Attention, Upsample, Downsample
from common_utils.resize_right import resize

# -------------参考biSeNet设计的DiffusionBiSeNet-----------------
class LocalNextNet(nn.Module):
    def __init__(self, in_channels=3, dim=64, depth=8):
        super(LocalNextNet,self).__init__()
        
        dims        = [dim] * depth
        emb_dim     = dims[0]
        self.depth  = depth
        self.layers_en  = nn.ModuleList([])
        self.layers_de  = nn.ModuleList([])

        # First block doesn't have a normalization layer
        self.layers_en.append(ConvNextBlock(in_channels, dims[0], emb_dim=emb_dim, norm=False))

        # Add the rest of the blocks
        for i in range(1, math.ceil(self.depth / 2)):
            self.layers_en.append(ConvNextBlock(dims[i - 1], dims[i], emb_dim=emb_dim, norm=True))
        
        # diffusion decoder
        for i in range(math.ceil(self.depth / 2), depth):
            self.layers_de.append(ConvNextBlock(2 * dims[i - 1],  dims[i], emb_dim=emb_dim, norm=True))

        # After all blocks, do a 1x1 conv to get the required amount of output channels
        self.final_conv     = nn.Conv2d(dims[depth - 1], 3, 1)

    def forward(self, x, time_embedding):
        residuals     = []
        for layer in self.layers_en[0: math.ceil(self.depth / 2)]:
            x = layer(x, time_embedding)
            residuals.append(x)
        
        x_seg = x.clone()
        
        for layer in self.layers_de[0: math.ceil(self.depth / 2)]:
            x = torch.cat((x, residuals.pop()), dim=1)
            x = layer(x, time_embedding)
        x = self.final_conv(x)

        return x
            
class BiSeNetSeg(nn.Module):
    def __init__(self, in_channels=3, dim=32, local_depth=8, global_mults=[1,2,4,8]):
        super(BiSeNetSeg, self).__init__()
        
        # basic backbone
        self.backbone = nn.ModuleList([])
        self.backbone.append(ConvNextBlock(in_channels, dim, emb_dim=dim, norm=False))
        self.backbone.append(ConvNextBlock(dim,         dim, emb_dim=dim, norm=True))
        self.backbone.append(ConvNextBlock(dim,         dim, emb_dim=dim, norm=True))
        self.backbone.append(ConvNextBlock(dim,         dim, emb_dim=dim, norm=True))
        
        # detail branch
        self.local_net  = LocalNextNet(in_channels=dim, dim=dim, depth=local_depth)
        
        # Global branch
        self.global_net = LocalNextNet(in_channels=dim, dim=dim, depth=local_depth*2)
        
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
            gen_img = self.local_net(x, time_embedding)
        elif type == 'img':
            gen_img = self.global_net(x, time_embedding)
        else:
            raise ValueError('type must be fg or img')
        
        return gen_img


if __name__ == '__main__':
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = '5'
    input = torch.rand(4, 3, 256, 256).cuda()
    model = BiSeNetSeg().cuda()
    model.eval()
    print(model)
    output = model(input)
    print('BiSeNet', output.size())

