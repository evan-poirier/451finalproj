
import functools
import random
import math
from PIL import Image

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision

from datasets import register
import cv2
from math import pi
from torchvision.transforms import InterpolationMode

import torch.nn.functional as F
def to_mask(mask):
    return transforms.ToTensor()(
        transforms.Grayscale(num_output_channels=1)(
            transforms.ToPILImage()(mask)))


def resize_fn(img, size):
    return transforms.ToTensor()(
        transforms.Resize(size)(
            transforms.ToPILImage()(img)))


@register('val')
class ValDataset(Dataset):
    def __init__(self, dataset, inp_size=None, augment=False):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment

        self.img_transform = transforms.Compose([
                transforms.Resize((inp_size, inp_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
        self.mask_transform = transforms.Compose([
                transforms.Resize((inp_size, inp_size), interpolation=Image.NEAREST),
                transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, mask = self.dataset[idx]

        return {
            'inp': self.img_transform(img),
            'gt': self.mask_transform(mask)
        }


@register('train')
class TrainDataset(Dataset):
    def __init__(self, dataset, size_min=None, size_max=None, inp_size=None,
                 augment=False, gt_resize=None):
        self.dataset = dataset
        self.size_min = size_min
        if size_max is None:
            size_max = size_min
        self.size_max = size_max
        self.augment = augment
        self.gt_resize = gt_resize

        self.inp_size = inp_size
        self.img_transform = transforms.Compose([
                transforms.Resize((self.inp_size, self.inp_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
        self.inverse_transform = transforms.Compose([
                transforms.Normalize(mean=[0., 0., 0.],
                                     std=[1/0.229, 1/0.224, 1/0.225]),
                transforms.Normalize(mean=[-0.485, -0.456, -0.406],
                                     std=[1, 1, 1])
            ])
        self.mask_transform = transforms.Compose([
                transforms.Resize((self.inp_size, self.inp_size)),
                transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, mask = self.dataset[idx]

        # random filp
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        img = transforms.Resize((self.inp_size, self.inp_size))(img)
        mask = transforms.Resize((self.inp_size, self.inp_size), interpolation=InterpolationMode.NEAREST)(mask)

        return {
            'inp': self.img_transform(img),
            'gt': self.mask_transform(mask)
        }


# Engineered-features (NDVI/shadow/edge) channels are 0-255 PNGs centered around
# 128. Map them to roughly [-1, 1] so they're on the same scale as the RGB
# channels after ImageNet normalization.
_FEAT_MEAN = [0.5, 0.5, 0.5]
_FEAT_STD = [0.5, 0.5, 0.5]
_RGB_MEAN = [0.485, 0.456, 0.406]
_RGB_STD = [0.229, 0.224, 0.225]


def _resize_rgb(img, size):
    return transforms.Resize((size, size))(img)


def _resize_nearest(img, size):
    return transforms.Resize((size, size), interpolation=InterpolationMode.NEAREST)(img)


def _stack6(rgb_pil, feats_pil):
    """ToTensor both, normalize, concat to (6, H, W)."""
    rgb_t = transforms.functional.to_tensor(rgb_pil)
    feats_t = transforms.functional.to_tensor(feats_pil)
    rgb_t = transforms.functional.normalize(rgb_t, _RGB_MEAN, _RGB_STD)
    feats_t = transforms.functional.normalize(feats_t, _FEAT_MEAN, _FEAT_STD)
    return torch.cat([rgb_t, feats_t], dim=0)


@register('val6')
class ValDataset6(Dataset):
    """6-channel val wrapper: expects (rgb, feats, mask) triples."""

    def __init__(self, dataset, inp_size=None, augment=False):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.mask_transform = transforms.Compose([
            transforms.Resize((inp_size, inp_size), interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        rgb, feats, mask = self.dataset[idx]
        rgb = _resize_rgb(rgb, self.inp_size)
        feats = _resize_nearest(feats, self.inp_size)  # features are spatially discrete; preserve edges
        return {
            'inp': _stack6(rgb, feats),
            'gt': self.mask_transform(mask),
        }


@register('train6')
class TrainDataset6(Dataset):
    """6-channel train wrapper: expects (rgb, feats, mask) triples."""

    def __init__(self, dataset, size_min=None, size_max=None, inp_size=None,
                 augment=False, gt_resize=None):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.mask_transform = transforms.Compose([
            transforms.Resize((inp_size, inp_size), interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        rgb, feats, mask = self.dataset[idx]

        if random.random() < 0.5:
            rgb = rgb.transpose(Image.FLIP_LEFT_RIGHT)
            feats = feats.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        rgb = _resize_rgb(rgb, self.inp_size)
        feats = _resize_nearest(feats, self.inp_size)
        return {
            'inp': _stack6(rgb, feats),
            'gt': self.mask_transform(mask),
        }


# 4-channel (RGB + raw NIR) — give the model the full spectral info without
# pre-computing engineered features. NIR is a 1-channel L-mode PNG written
# alongside the RGB chip by make_tiles.py.
_NIR_MEAN = [0.5]
_NIR_STD = [0.5]


def _stack4(rgb_pil, nir_pil):
    """ToTensor + normalize each, concat to (4, H, W)."""
    rgb_t = transforms.functional.to_tensor(rgb_pil)
    nir_t = transforms.functional.to_tensor(nir_pil)  # L-mode → (1, H, W)
    rgb_t = transforms.functional.normalize(rgb_t, _RGB_MEAN, _RGB_STD)
    nir_t = transforms.functional.normalize(nir_t, _NIR_MEAN, _NIR_STD)
    return torch.cat([rgb_t, nir_t], dim=0)


@register('val4')
class ValDataset4(Dataset):
    """4-channel val wrapper: expects (rgb, nir, mask) triples."""

    def __init__(self, dataset, inp_size=None, augment=False):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.mask_transform = transforms.Compose([
            transforms.Resize((inp_size, inp_size), interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        rgb, nir, mask = self.dataset[idx]
        rgb = _resize_rgb(rgb, self.inp_size)
        nir = _resize_rgb(nir, self.inp_size)
        return {
            'inp': _stack4(rgb, nir),
            'gt': self.mask_transform(mask),
        }


@register('train4')
class TrainDataset4(Dataset):
    """4-channel train wrapper: expects (rgb, nir, mask) triples."""

    def __init__(self, dataset, size_min=None, size_max=None, inp_size=None,
                 augment=False, gt_resize=None):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.mask_transform = transforms.Compose([
            transforms.Resize((inp_size, inp_size), interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        rgb, nir, mask = self.dataset[idx]

        if random.random() < 0.5:
            rgb = rgb.transpose(Image.FLIP_LEFT_RIGHT)
            nir = nir.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        rgb = _resize_rgb(rgb, self.inp_size)
        nir = _resize_rgb(nir, self.inp_size)
        return {
            'inp': _stack4(rgb, nir),
            'gt': self.mask_transform(mask),
        }