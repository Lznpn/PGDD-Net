#!/usr/bin/env python3

import torchvision.transforms as transforms
import torch
import torch.nn as nn

class AddGaussianNoise(nn.Module):
    def __init__(self, mean=0., std=1., p=0.5):
        super().__init__()
        self.std = std
        self.mean = mean
        self.p = p
        
    def forward(self, tensor):
        if torch.rand(1) < self.p:
            noise = torch.randn(tensor.size(), device=tensor.device, dtype=tensor.dtype)
            return tensor + noise * self.std + self.mean
        return tensor
        
    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)

class TwoCropTransformAsymmetric:
    """Asymmetric two crop transform with weak and strong augmentations"""
    def __init__(self, weak_transform, strong_transform):
        self.weak_transform = weak_transform
        self.strong_transform = strong_transform

    def __call__(self, x):
        return [self.weak_transform(x), self.strong_transform(x)]

def get_transforms(name="train", norm="0.5", size=299):

    img_size = size
    if norm == "imagenet":
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    elif norm == "0.5":
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]
    else:
        mean = [0, 0, 0]
        std = [1, 1, 1]

    if name == "test":
        # Test transform
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    elif name == "weak":
        # Weak transform - preserves more original features
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.55),
            transforms.RandomResizedCrop(size=img_size, scale=(0.9, 1.0)),
            transforms.RandomApply([
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.07)
            ], p=0.6),
            transforms.ToTensor(),
            AddGaussianNoise(mean=0., std=0.01, p=0.3),
            transforms.Normalize(mean=mean, std=std),
        ])
    elif name == "strong":
        # Strong transform - improves generalization
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomResizedCrop(size=img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.65),
            transforms.RandomApply([
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15)
            ], p=0.75),
            transforms.ToTensor(),
            AddGaussianNoise(mean=0., std=0.02, p=0.5),
            transforms.RandomErasing(p=0.65, scale=(0.02, 0.2), ratio=(0.5, 2.0), inplace=True),
            transforms.Normalize(mean=mean, std=std),
        ])
    else:
        raise NotImplementedError
    