"""
Training script for CSRNet
Usage: python train.py
"""

import sys
import os
import warnings
from model import CSRNet
from utils import save_checkpoint
import torch
import torch.nn as nn
from torch.autograd import Variable
from torchvision import datasets, transforms
import numpy as np
import argparse
import json
import cv2
import dataset
import time

warnings.filterwarnings("ignore")


def train(args):
    """Main training function"""
    
    # Create output directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load the model
    model = CSRNet()
    model = model.cuda() if args.use_cuda else model
    
    # Define loss function and optimizer
    criterion = nn.MSELoss(reduction='sum')
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=0.95, weight_decay=5e-4)
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.decay_step, gamma=0.1)
    
    # Load training data
    print("Loading training data...")
    train_loader = torch.utils.data.DataLoader(
        dataset.CrowdDataset(args.train_img_root, args.train_gt_root, 
                            gt_downsample=8, phase='train'),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    
    # Load validation data if provided
    if args.val_img_root:
        print("Loading validation data...")
        val_loader = torch.utils.data.DataLoader(
            dataset.CrowdDataset(args.val_img_root, args.val_gt_root,
                                gt_downsample=8, phase='test'),
            batch_size=1, shuffle=False, num_workers=args.workers)
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Starting training for {args.epochs} epochs...")
    
    best_mae = float('inf')
    
    for epoch in range(args.start_epoch, args.epochs):
        # Training phase
        model.train()
        epoch_loss = 0
        epoch_mae = 0
        
        for i, (img, target) in enumerate(train_loader):
            if args.use_cuda:
                img = img.cuda()
                target = target.type(torch.FloatTensor).unsqueeze(0).cuda()
            else:
                target = target.type(torch.FloatTensor).unsqueeze(0)
            
            # Forward pass
            output = model(img)
            
            # Calculate loss
            loss = criterion(output, target)
            
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Statistics
            epoch_loss += loss.item()
            mae = abs(output.data.sum() - target.sum())
            epoch_mae += mae.item()
            
            if (i + 1) % args.print_freq == 0:
                print(f'Epoch [{epoch+1}/{args.epochs}], Step [{i+1}/{len(train_loader)}], '
                      f'Loss: {loss.item():.4f}, MAE: {mae:.2f}')
        
        # Update learning rate
        scheduler.step()
        
        # Calculate average metrics
        avg_loss = epoch_loss / len(train_loader)
        avg_mae = epoch_mae / len(train_loader)
        
        print(f'\nEpoch [{epoch+1}/{args.epochs}] Summary:')
        print(f'Average Loss: {avg_loss:.4f}, Average MAE: {avg_mae:.2f}')
        
        # Validation phase
        if args.val_img_root and (epoch + 1) % args.val_freq == 0:
            val_mae = validate(model, val_loader, criterion, args.use_cuda)
            print(f'Validation MAE: {val_mae:.2f}')
            
            # Save best model
            if val_mae < best_mae:
                best_mae = val_mae
                save_checkpoint({
                    'epoch': epoch + 1,
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'best_mae': best_mae,
                }, True, filename=os.path.join(args.save_dir, 'checkpoint_best.pth.tar'))
                print(f'Best model saved with MAE: {best_mae:.2f}')
        
        # Save checkpoint
        if (epoch + 1) % args.save_freq == 0:
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, False, filename=os.path.join(args.save_dir, f'checkpoint_epoch_{epoch+1}.pth.tar'))
    
    print('\nTraining completed!')


def validate(model, val_loader, criterion, use_cuda):
    """Validation function"""
    model.eval()
    mae = 0
    
    with torch.no_grad():
        for i, (img, target) in enumerate(val_loader):
            if use_cuda:
                img = img.cuda()
                target = target.type(torch.FloatTensor).unsqueeze(0).cuda()
            else:
                target = target.type(torch.FloatTensor).unsqueeze(0)
            
            output = model(img)
            mae += abs(output.data.sum() - target.sum()).item()
    
    mae = mae / len(val_loader)
    return mae


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CSRNet Training')
    
    # Dataset paths
    parser.add_argument('--train_img_root', type=str, default='./data/train/images',
                      help='Path to training images')
    parser.add_argument('--train_gt_root', type=str, default='./data/train/ground_truth',
                      help='Path to training ground truth density maps')
    parser.add_argument('--val_img_root', type=str, default='./data/val/images',
                      help='Path to validation images')
    parser.add_argument('--val_gt_root', type=str, default='./data/val/ground_truth',
                      help='Path to validation ground truth density maps')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=1,
                      help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=400,
                      help='Number of epochs to train')
    parser.add_argument('--start_epoch', type=int, default=0,
                      help='Starting epoch')
    parser.add_argument('--lr', type=float, default=1e-7,
                      help='Initial learning rate')
    parser.add_argument('--decay_step', type=int, default=200,
                      help='Step size for learning rate decay')
    
    # System parameters
    parser.add_argument('--workers', type=int, default=4,
                      help='Number of data loading workers')
    parser.add_argument('--use_cuda', action='store_true', default=True,
                      help='Use CUDA if available')
    parser.add_argument('--seed', type=int, default=1,
                      help='Random seed')
    
    # Output parameters
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                      help='Directory to save checkpoints')
    parser.add_argument('--print_freq', type=int, default=10,
                      help='Print frequency')
    parser.add_argument('--save_freq', type=int, default=10,
                      help='Save checkpoint frequency')
    parser.add_argument('--val_freq', type=int, default=5,
                      help='Validation frequency')
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    
    # Check CUDA availability
    args.use_cuda = args.use_cuda and torch.cuda.is_available()
    print(f"Using CUDA: {args.use_cuda}")
    
    # Start training
    train(args)
