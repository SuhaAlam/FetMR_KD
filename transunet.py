"""
transunet.py — compact TransUNet (Chen et al., 2021) for 2D or 3D.
CNN encoder (3 down-sampling stages, skips) -> Vision Transformer on the 1/16 feature map
-> cascaded up-sampling decoder with skip connections (as in the original TransUNet).
"""
import torch, torch.nn as nn
from monai.networks.blocks import TransformerBlock


def conv(nd):
    return nn.Conv2d if nd == 2 else nn.Conv3d


def norm(nd):
    return nn.InstanceNorm2d if nd == 2 else nn.InstanceNorm3d


class ConvBlock(nn.Module):
    def __init__(self, nd, cin, cout, stride=1):
        super().__init__()
        C, N = conv(nd), norm(nd)
        self.b = nn.Sequential(C(cin, cout, 3, stride, 1, bias=False), N(cout, affine=True), nn.LeakyReLU(0.01, True),
                               C(cout, cout, 3, 1, 1, bias=False), N(cout, affine=True), nn.LeakyReLU(0.01, True))

    def forward(self, x):
        return self.b(x)


class TransUNet(nn.Module):
    def __init__(self, spatial_dims, in_channels, out_channels, img_size, channels=(32, 64, 128, 256),
                 hidden_size=384, num_layers=8, num_heads=6, mlp_dim=1536, dropout=0.1):
        super().__init__()
        nd = spatial_dims; C = conv(nd)
        self.nd = nd
        self.enc0 = ConvBlock(nd, in_channels, channels[0])            # 1/1
        self.enc1 = ConvBlock(nd, channels[0], channels[1], 2)         # 1/2
        self.enc2 = ConvBlock(nd, channels[1], channels[2], 2)         # 1/4
        self.enc3 = ConvBlock(nd, channels[2], channels[3], 2)         # 1/8
        self.patch = C(channels[3], hidden_size, 2, 2)                 # 1/16 tokens
        self.grid = tuple(s // 16 for s in img_size)
        n_tok = 1
        for g in self.grid:
            n_tok *= g
        self.pos = nn.Parameter(torch.zeros(1, n_tok, hidden_size)); nn.init.trunc_normal_(self.pos, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(hidden_size, mlp_dim, num_heads, dropout) for _ in range(num_layers)])
        self.ln = nn.LayerNorm(hidden_size)
        Up = nn.ConvTranspose2d if nd == 2 else nn.ConvTranspose3d
        self.up4 = Up(hidden_size, channels[3], 2, 2); self.dec3 = ConvBlock(nd, 2 * channels[3], channels[3])
        self.up3 = Up(channels[3], channels[2], 2, 2); self.dec2 = ConvBlock(nd, 2 * channels[2], channels[2])
        self.up2 = Up(channels[2], channels[1], 2, 2); self.dec1 = ConvBlock(nd, 2 * channels[1], channels[1])
        self.up1 = Up(channels[1], channels[0], 2, 2); self.dec0 = ConvBlock(nd, 2 * channels[0], channels[0])
        self.out = C(channels[0], out_channels, 1)

    def forward(self, x):
        s0 = self.enc0(x); s1 = self.enc1(s0); s2 = self.enc2(s1); s3 = self.enc3(s2)
        t = self.patch(s3)
        B, Ch = t.shape[:2]; sp = t.shape[2:]
        t = t.flatten(2).transpose(1, 2)
        t = self.drop(t + self.pos)
        for blk in self.blocks:
            t = blk(t)
        t = self.ln(t).transpose(1, 2).reshape(B, Ch, *sp)
        y = self.dec3(torch.cat([self.up4(t), s3], 1))
        y = self.dec2(torch.cat([self.up3(y), s2], 1))
        y = self.dec1(torch.cat([self.up2(y), s1], 1))
        y = self.dec0(torch.cat([self.up1(y), s0], 1))
        return self.out(y)
