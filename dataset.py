"""
Dataset loader for CSRNet crowd counting
Handles image loading and density map generation
"""

import os
import random
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
from image import *
import torchvision.transforms.functional as F


class CrowdDataset(Dataset):
    def __init__(self, img_root, gt_dmap_root, gt_downsample=1, phase='train'):
        """
        Args:
            img_root: Path to images
            gt_dmap_root: Path to ground truth density maps
            gt_downsample: Downsample factor for ground truth
            phase: 'train' or 'test'
        """
        self.img_root = img_root
        self.gt_dmap_root = gt_dmap_root
        self.gt_downsample = gt_downsample
        self.phase = phase
        
        self.img_names = [filename for filename in os.listdir(img_root) 
                         if os.path.isfile(os.path.join(img_root, filename))]
        self.num_samples = len(self.img_names)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img = Image.open(os.path.join(self.img_root, img_name)).convert('RGB')
        
        # Load density map
        gt_dmap_name = img_name.replace('.jpg', '.npy').replace('.png', '.npy')
        gt_dmap = np.load(os.path.join(self.gt_dmap_root, gt_dmap_name))
        
        # Downsample ground truth if needed
        if self.gt_downsample > 1:
            ds_rows = int(gt_dmap.shape[0] // self.gt_downsample)
            ds_cols = int(gt_dmap.shape[1] // self.gt_downsample)
            gt_dmap = gt_dmap[:ds_rows*self.gt_downsample, :ds_cols*self.gt_downsample]
            gt_dmap = gt_dmap.reshape((ds_rows, self.gt_downsample, ds_cols, self.gt_downsample)).sum(axis=(1,3))
        
        if self.phase == 'train':
            # Data augmentation for training
            img, gt_dmap = self._train_transform(img, gt_dmap)
        else:
            # Just convert to tensor for testing
            img = F.to_tensor(img)
            img = F.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            gt_dmap = torch.from_numpy(gt_dmap).unsqueeze(0)
        
        return img, gt_dmap
    
    def _train_transform(self, img, den):
        """Apply data augmentation during training"""
        # Random crop
        crop_size = (int(img.size[0] / 2), int(img.size[1] / 2))
        if random.randint(0, 9) <= -1:
            dx = int(random.randint(0, 1) * img.size[0] * 1. / 2)
            dy = int(random.randint(0, 1) * img.size[1] * 1. / 2)
        else:
            dx = int(random.random() * img.size[0] * 1. / 2)
            dy = int(random.random() * img.size[1] * 1. / 2)
        
        img = img.crop((dx, dy, crop_size[0] + dx, crop_size[1] + dy))
        den = den[dy:crop_size[1] + dy, dx:crop_size[0] + dx]
        
        # Random horizontal flip
        if random.random() > 0.8:
            img = F.hflip(img)
            den = np.fliplr(den)
        
        # Convert to tensor and normalize
        img = F.to_tensor(img)
        img = F.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        den = torch.from_numpy(den.copy()).unsqueeze(0)
        
        return img, den


def load_data(img_path, train=False):
    """
    Load a single image for inference
    """
    gt_path = img_path.replace('.jpg', '.h5').replace('images', 'ground_truth')
    img = Image.open(img_path).convert('RGB')
    
    img = F.to_tensor(img)
    img = F.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    
    return img
