"""Grayscale/colour pairs in CIE Lab space.

The L (lightness) channel is the grayscale input; the a/b chroma channels are
the target. Predicting only chroma keeps the input structure intact and makes
the loss focus on colour instead of re-learning brightness.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD

AB_SCALE = 110.0
_XYZ = torch.tensor([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
_WHITE = torch.tensor([0.950456, 1.0, 1.088754])


def rgb_to_lab(rgb):
    """rgb: [..., 3, H, W] in [0, 1] -> Lab with L in [0, 100]."""
    linear = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = torch.einsum("ij,...jhw->...ihw", _XYZ.to(rgb), linear) / _WHITE.to(rgb)[:, None, None]
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-8) ** (1 / 3), 7.787 * xyz + 16 / 116)
    lightness = 116 * f[..., 1:2, :, :] - 16
    a = 500 * (f[..., 0:1, :, :] - f[..., 1:2, :, :])
    b = 200 * (f[..., 1:2, :, :] - f[..., 2:3, :, :])
    return torch.cat([lightness, a, b], dim=-3)


def lab_to_rgb(lab):
    lightness, a, b = lab[..., 0:1, :, :], lab[..., 1:2, :, :], lab[..., 2:3, :, :]
    fy = (lightness + 16) / 116
    f = torch.cat([fy + a / 500, fy, fy - b / 200], dim=-3)
    xyz = torch.where(f > 0.2068966, f ** 3, (f - 16 / 116) / 7.787) * _WHITE.to(lab)[:, None, None]
    linear = torch.einsum("ij,...jhw->...ihw", torch.linalg.inv(_XYZ).to(lab), xyz).clamp(0, 1)
    rgb = torch.where(linear > 0.0031308, 1.055 * linear.clamp(min=1e-8) ** (1 / 2.4) - 0.055, 12.92 * linear)
    return rgb.clamp(0, 1)


def lightness_to_input(lightness):
    """L in [0, 100] -> 3-channel ImageNet-normalised grayscale, as the encoder expects."""
    gray = (lightness / 100).expand(*lightness.shape[:-3], 3, *lightness.shape[-2:])
    mean = torch.tensor(IMAGENET_MEAN).to(gray)[:, None, None]
    std = torch.tensor(IMAGENET_STD).to(gray)[:, None, None]
    return (gray - mean) / std


class ColorizationDataset(Dataset):
    """Wraps a uint8 [N, S, S, 3] array; returns (L, ab/110) tensors."""

    def __init__(self, images, crop=None, train=False):
        self.images = images
        self.crop = crop
        self.train = train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = np.asarray(self.images[index])
        size = image.shape[0]
        crop = self.crop or size
        if self.train:
            top, left = np.random.randint(0, size - crop + 1, size=2)
            image = image[top:top + crop, left:left + crop]
            if np.random.rand() < 0.5:
                image = image[:, ::-1]
        elif crop != size:
            offset = (size - crop) // 2
            image = image[offset:offset + crop, offset:offset + crop]
        rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        lab = rgb_to_lab(rgb)
        return lab[:1], lab[1:] / AB_SCALE
