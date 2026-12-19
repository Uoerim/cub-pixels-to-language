"""U-Net colorizer whose contracting path is the Milestone 1 ResNet encoder."""
import torch
import torch.nn.functional as F
from torch import nn


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
    )


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.block = conv_block(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class ColorizationUNet(nn.Module):
    """Input: ImageNet-normalised 3-channel grayscale. Output: ab / 110 in [-1, 1].

    ``encoder`` is any ResNet-style ``BaseEncoder`` whose ``features`` is
    [conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4]. Swapping the
    encoder (scratch CNN, other backbone) needs no change to the training loop.
    """

    def __init__(self, encoder, freeze_stages=2):
        super().__init__()
        f = encoder.features
        self.stem = nn.Sequential(f[0], f[1], f[2])        # /2, 64
        self.pool = f[3]
        self.stages = nn.ModuleList([f[4], f[5], f[6], f[7]])  # /4 64, /8 128, /16 256, /32 512
        channels = [64, 64, 128, 256, 512]
        if encoder.feature_dim != 512:
            raise ValueError("ColorizationUNet expects a ResNet-18/34 style encoder (512 output channels).")
        self.frozen = [self.stem] + list(self.stages[: max(0, freeze_stages - 1)]) if freeze_stages > 0 else []
        for module in self.frozen:
            module.requires_grad_(False)
        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 64, 32)
        self.head = nn.Sequential(nn.Conv2d(32 + 1, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, 2, 1), nn.Tanh())
        self.channels = channels

    def train(self, mode=True):
        super().train(mode)
        for module in self.frozen:
            module.eval()
        return self

    def forward(self, x):
        size = x.shape[-2:]
        s0 = self.stem(x)
        s1 = self.stages[0](self.pool(s0))
        s2 = self.stages[1](s1)
        s3 = self.stages[2](s2)
        s4 = self.stages[3](s3)
        y = self.up4(s4, s3)
        y = self.up3(y, s2)
        y = self.up2(y, s1)
        y = self.up1(y, s0)
        y = F.interpolate(y, size=size, mode="bilinear", align_corners=False)
        gray = x[:, :1]
        return self.head(torch.cat([y, gray], dim=1))
