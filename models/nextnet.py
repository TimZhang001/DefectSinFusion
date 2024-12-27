import math

import torch
from torch import nn

from models.modules import ConvNextBlock, SinusoidalPosEmb


class NextNet(nn.Module):
    """
    A backbone model comprised of a chain of ConvNext blocks, with skip connections.
    The skip connections are connected similar to a "U-Net" structure (first to last, middle to middle, etc).
    """
    def __init__(self, in_channels=3, out_channels=3, depth=16, filters_per_layer=64):
        """
        Args:
            in_channels (int):
                Number of input image channels.
            out_channels (int):
                Number of network output channels.
            depth (int):
                Number of ConvNext blocks in the network.
            filters_per_layer (int):
                Base dimension in each ConvNext block.
            frame_conditioned (bool):
                Whether to condition the network on the difference between the current and previous frames. Should
                be True when training a DDPM frame predictor.
        """
        super().__init__()

        if isinstance(filters_per_layer, (list, tuple)):
            dims = filters_per_layer
        else:
            dims = [filters_per_layer] * depth

        time_dim   = dims[0]
        emb_dim    = time_dim
        self.depth = depth
        self.layers = nn.ModuleList([])

        # First block doesn't have a normalization layer
        self.layers.append(ConvNextBlock(in_channels, dims[0], emb_dim=emb_dim, norm=False))

        for i in range(1, math.ceil(self.depth / 2)):
            self.layers.append(ConvNextBlock(dims[i - 1], dims[i], emb_dim=emb_dim, norm=True))
        for i in range(math.ceil(self.depth / 2), depth):
            self.layers.append(ConvNextBlock(2 * dims[i - 1], dims[i], emb_dim=emb_dim, norm=True))

        # After all blocks, do a 1x1 conv to get the required amount of output channels
        self.final_conv = nn.Conv2d(dims[depth - 1], out_channels, 1)

        # Encoder for positional embedding of timestep
        self.time_encoder = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.GELU(),
            nn.Linear(time_dim * 4, time_dim)
        )

    def forward(self, x, t, type='fg'):
        embedding = self.time_encoder(t)

        residuals = []
        for layer in self.layers[0: math.ceil(self.depth / 2)]:
            x = layer(x, embedding)
            residuals.append(x)

        for layer in self.layers[math.ceil(self.depth / 2): self.depth]:
            x = torch.cat((x, residuals.pop()), dim=1)
            x = layer(x, embedding)

        y = self.final_conv(x)
        return y, None


class NextNetSeg(nn.Module):
    def __init__(self, in_channels=3, dim=64, depth=8, with_emb=True):
        super(NextNetSeg, self).__init__()
        
        dims            = [dim] * depth
        emb_dim         = dims[0]
        self.depth      = depth
        self.layers_en  = nn.ModuleList([])
        self.layers_de  = nn.ModuleList([])
        self.layers_seg = nn.ModuleList([])
        self.with_emb   = with_emb

        # Encoder for positional embedding of timestep
        if self.with_emb:
            self.time_encoder = nn.Sequential(SinusoidalPosEmb(emb_dim),
                                            nn.Linear(emb_dim, emb_dim * 4),
                                            nn.GELU(),
                                            nn.Linear(emb_dim * 4, emb_dim))

        # First block doesn't have a normalization layer
        self.layers_en.append(ConvNextBlock(in_channels, dims[0], emb_dim=emb_dim, norm=False))

        # Add the rest of the blocks
        for i in range(1, math.ceil(self.depth / 2)):
            self.layers_en.append(ConvNextBlock(dims[i - 1], dims[i], emb_dim=emb_dim, norm=True))
        
        # diffusion decoder
        for i in range(math.ceil(self.depth / 2), depth):
            self.layers_de.append(ConvNextBlock(2 * dims[i - 1],  dims[i], emb_dim=emb_dim, norm=True))

        # segment decoder
        for i in range(math.ceil(self.depth / 2), depth):
            if i == math.ceil(self.depth / 2):
                dim_in  = int(dims[i - 1] + dims[i - 1])
            else:
                dim_in  = int(dims[i - 1] + dims[i - 1] / 2)
            dim_out = int(dims[i] / 2)
            self.layers_seg.append(ConvNextBlock(dim_in,  dim_out, emb_dim=None, norm=True))

        # After all blocks, do a 1x1 conv to get the required amount of output channels
        self.final_conv     = nn.Conv2d(dims[depth - 1], 3, 1)
        self.final_conv_seg = nn.Conv2d(int(dims[depth - 1]/2), 1, 1)

    def forward(self, x, t, type='fg'):
        
        if self.with_emb:
            embedding = self.time_encoder(t)  
        else:
            embedding = t
        
        residuals     = []
        residuals_seg = []
        for layer in self.layers_en[0: math.ceil(self.depth / 2)]:
            x = layer(x, embedding)
            residuals.append(x)
            residuals_seg.append(x)
        
        x_seg = x.clone()
        
        for layer in self.layers_de[0: math.ceil(self.depth / 2)]:
            x = torch.cat((x, residuals.pop()), dim=1)
            x = layer(x, embedding)
        x = self.final_conv(x)

        for layer in self.layers_seg[0: math.ceil(self.depth / 2)]:
            x_seg = torch.cat((x_seg, residuals_seg.pop()), dim=1)
            x_seg = layer(x_seg, embedding)
        x_seg = self.final_conv_seg(x_seg)

        return x, x_seg
    

