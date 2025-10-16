"""
Data preparation script for CSRNet
Generate ground truth density maps from point annotations
"""

import numpy as np
import os
import argparse
import json
from PIL import Image
import scipy.io as io
import h5py
from image import gaussian_filter_density, create_density_map_from_points
from tqdm import tqdm


def generate_density_maps(img_root, gt_root, output_root):
    """
    Generate density maps from ground truth annotations
    
    Args:
        img_root: Path to images
        gt_root: Path to ground truth annotations
        output_root: Path to save density maps
    """
    os.makedirs(output_root, exist_ok=True)
    
    img_files = [f for f in os.listdir(img_root) if f.endswith(('.jpg', '.png'))]
    
    print(f"Generating density maps for {len(img_files)} images...")
    
    for img_file in tqdm(img_files):
        # Load image to get shape
        img_path = os.path.join(img_root, img_file)
        img = Image.open(img_path)
        img_shape = img.size[::-1]  # (height, width)
        
        # Load ground truth points
        gt_file = img_file.replace('.jpg', '.mat').replace('.png', '.mat')
        gt_path = os.path.join(gt_root, gt_file)
        
        if not os.path.exists(gt_path):
            print(f"Warning: Ground truth not found for {img_file}")
            continue
        
        # Load annotations (assuming MATLAB format with 'image_info' key)
        try:
            gt_data = io.loadmat(gt_path)
            points = gt_data['image_info'][0, 0][0, 0][0]  # Adjust based on your data structure
        except:
            try:
                gt_data = h5py.File(gt_path, 'r')
                points = np.array(gt_data['points'])
            except:
                print(f"Warning: Could not load ground truth for {img_file}")
                continue
        
        # Generate density map
        density_map = create_density_map_from_points(img_shape, points)
        
        # Save density map
        output_file = img_file.replace('.jpg', '.npy').replace('.png', '.npy')
        output_path = os.path.join(output_root, output_file)
        np.save(output_path, density_map)
    
    print(f"Density maps saved to {output_root}")


def create_dataset_json(img_root, output_file):
    """
    Create JSON file listing all images in dataset
    
    Args:
        img_root: Path to images
        output_file: Path to output JSON file
    """
    img_files = [f for f in os.listdir(img_root) if f.endswith(('.jpg', '.png'))]
    img_files.sort()
    
    data = [os.path.join(img_root, f) for f in img_files]
    
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=4)
    
    print(f"Dataset JSON created: {output_file} ({len(data)} images)")


def split_dataset(img_root, train_ratio=0.8, val_ratio=0.1):
    """
    Split dataset into train/val/test sets
    
    Args:
        img_root: Path to images
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
    """
    img_files = [f for f in os.listdir(img_root) if f.endswith(('.jpg', '.png'))]
    img_files.sort()
    
    n = len(img_files)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    
    train_files = img_files[:n_train]
    val_files = img_files[n_train:n_train + n_val]
    test_files = img_files[n_train + n_val:]
    
    print(f"Dataset split:")
    print(f"  Train: {len(train_files)} images")
    print(f"  Val: {len(val_files)} images")
    print(f"  Test: {len(test_files)} images")
    
    # Create JSON files
    splits = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }
    
    for split_name, files in splits.items():
        output_file = f"{split_name}.json"
        data = [os.path.join(img_root, f) for f in files]
        with open(output_file, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"  {split_name}.json created")


def prepare_shanghai_tech(data_root, part='A'):
    """
    Prepare ShanghaiTech dataset
    
    Args:
        data_root: Path to ShanghaiTech dataset root
        part: 'A' or 'B'
    """
    print(f"Preparing ShanghaiTech Part {part} dataset...")
    
    # Paths
    part_root = os.path.join(data_root, f"part_{part}")
    
    # Process train set
    train_img_root = os.path.join(part_root, "train_data", "images")
    train_gt_root = os.path.join(part_root, "train_data", "ground_truth")
    train_output_root = os.path.join(part_root, "train_data", "density_maps")
    
    if os.path.exists(train_img_root):
        generate_density_maps(train_img_root, train_gt_root, train_output_root)
        create_dataset_json(train_img_root, f"part_{part}_train.json")
    
    # Process test set
    test_img_root = os.path.join(part_root, "test_data", "images")
    test_gt_root = os.path.join(part_root, "test_data", "ground_truth")
    test_output_root = os.path.join(part_root, "test_data", "density_maps")
    
    if os.path.exists(test_img_root):
        generate_density_maps(test_img_root, test_gt_root, test_output_root)
        create_dataset_json(test_img_root, f"part_{part}_test.json")
    
    print(f"ShanghaiTech Part {part} preparation completed!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare dataset for CSRNet')
    
    parser.add_argument('--dataset', type=str, default='custom',
                       choices=['custom', 'shanghaitech'],
                       help='Dataset type')
    parser.add_argument('--img_root', type=str, default='./data/images',
                       help='Path to images')
    parser.add_argument('--gt_root', type=str, default='./data/ground_truth',
                       help='Path to ground truth annotations')
    parser.add_argument('--output_root', type=str, default='./data/density_maps',
                       help='Path to save density maps')
    parser.add_argument('--split', action='store_true',
                       help='Split dataset into train/val/test')
    parser.add_argument('--shanghai_root', type=str, default='./ShanghaiTech',
                       help='Path to ShanghaiTech dataset root')
    parser.add_argument('--part', type=str, default='A', choices=['A', 'B'],
                       help='ShanghaiTech part (A or B)')
    
    args = parser.parse_args()
    
    if args.dataset == 'shanghaitech':
        prepare_shanghai_tech(args.shanghai_root, args.part)
    else:
        generate_density_maps(args.img_root, args.gt_root, args.output_root)
        
        if args.split:
            split_dataset(args.img_root)
        else:
            create_dataset_json(args.img_root, 'dataset.json')
