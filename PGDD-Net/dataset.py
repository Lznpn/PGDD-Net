#!/usr/bin/env python3

import os
from PIL import Image
import torch
from torch.utils.data import Dataset


class CustomImageDataset(Dataset):
    
    def __init__(self, data_dict, root_dir, transform=None):
        self.data_dict = data_dict
        self.root_dir = root_dir
        self.transform = transform
        self.img_names = list(data_dict.keys())

    def __len__(self):
        return len(self.data_dict)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        img_name = self.img_names[idx]
        img_path = os.path.join(self.root_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        
        label = int(self.data_dict[img_name])
        
        if self.transform:
            image = self.transform(image)
        
        return image, label, img_name
