# CSRNet - Crowd Counting Quick Start Guide

## What You Have Now

I've implemented a complete **CSRNet (Convolutional Neural Network for Crowd Counting)** system based on the paper and GitHub repository you provided. Here's what's included:

### Core Files:

1. **`model.py`** - CSRNet architecture with VGG16 frontend + dilated convolution backend
2. **`train.py`** - Complete training script with validation
3. **`test.py`** - Inference script for counting people in images
4. **`dataset.py`** - PyTorch dataset loader for training
5. **`image.py`** - Density map generation using Gaussian kernels
6. **`utils.py`** - Helper functions for checkpoints, metrics, visualization
7. **`prepare_data.py`** - Data preparation for custom datasets
8. **`demo.py`** - Quick demo to verify everything works

## Quick Start (3 Steps)

### Step 1: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 2: Test the Implementation

```powershell
python demo.py
```

This will:

- ✅ Test the model architecture
- ✅ Generate sample density maps
- ✅ Run a full prediction pipeline
- ✅ Save visualization images

### Step 3: Get a Dataset

**Option A: ShanghaiTech Dataset (Recommended)**

Download from: https://drive.google.com/open?id=16dhJn7k4FWVwByRsQAEpl9lwjuV03jVI

Then prepare:

```powershell
python prepare_data.py --dataset shanghaitech --shanghai_root ./ShanghaiTech --part A
```

**Option B: Use Your Own Images**

1. Organize your images and annotations:

```
data/
├── train/
│   ├── images/          # Your images
│   └── ground_truth/    # Annotation files (.mat with point coordinates)
└── test/
    ├── images/
    └── ground_truth/
```

2. Generate density maps:

```powershell
python prepare_data.py --img_root ./data/train/images --gt_root ./data/train/ground_truth --output_root ./data/train/density_maps
```

## Training

Once you have prepared data:

```powershell
python train.py --train_img_root ./data/train/images --train_gt_root ./data/train/density_maps --val_img_root ./data/val/images --val_gt_root ./data/val/density_maps --epochs 400
```

**Key Parameters:**

- `--epochs 400` - Number of training epochs (recommended: 400)
- `--lr 1e-7` - Learning rate (default works well)
- `--batch_size 1` - Keep at 1 due to varying image sizes
- `--save_dir ./checkpoints` - Where to save model weights

## Inference (Counting People)

After training (or download a pre-trained model):

**Single Image:**

```powershell
python test.py --checkpoint ./checkpoints/model_best.pth.tar --image ./crowd_image.jpg --visualize
```

**Multiple Images:**

```powershell
python test.py --checkpoint ./checkpoints/model_best.pth.tar --image_dir ./test_images --output_dir ./results
```

## Understanding the Model

### How CSRNet Works:

1. **Input:** RGB image of any size
2. **Frontend:** VGG16 extracts features (pretrained on ImageNet)
3. **Backend:** Dilated convolutions with increasing receptive fields
4. **Output:** Density map (1/8th resolution of input)
5. **Count:** Sum of all values in the density map = crowd count

### Why Density Maps?

Instead of detecting individual people (hard in dense crowds), CSRNet:

- Predicts a "density map" where each pixel's value represents local crowd density
- Uses Gaussian kernels centered at each person
- The sum of the entire map = total count
- Works even when people overlap or are partially visible

### Architecture Details:

```
Input: [B, 3, H, W]
    ↓
VGG16 Frontend (10 layers):
  Conv3-64 → Conv3-64 → MaxPool →
  Conv3-128 → Conv3-128 → MaxPool →
  Conv3-256 → Conv3-256 → Conv3-256 → MaxPool →
  Conv3-512 → Conv3-512 → Conv3-512
    ↓
Dilated Conv Backend:
  DilConv3-512 → DilConv3-512 → DilConv3-512 →
  DilConv3-256 → DilConv3-128 → DilConv3-64
    ↓
Output Layer: Conv1-1
    ↓
Output: [B, 1, H/8, W/8] (Density Map)
```

## Expected Results

**ShanghaiTech Dataset:**

- Part A (congested): MAE ~66-68
- Part B (sparse): MAE ~10-11

**MAE = Mean Absolute Error** (average difference between predicted and true counts)

## Project for Ujjain Satellite Images

To count crowds in satellite images of Ujjain:

1. **Get Satellite Images:**

   - Use the `get_ujjain_satellite_images.py` script we created earlier
   - Or use high-resolution imagery from other sources

2. **Annotate Images:**

   - Mark each person's location (x, y coordinates)
   - Save as .mat files with 'points' array

3. **Prepare Dataset:**

```powershell
python prepare_data.py --img_root ./ujjain_images --gt_root ./ujjain_annotations --output_root ./ujjain_density_maps
```

4. **Train:**

```powershell
python train.py --train_img_root ./ujjain_images --train_gt_root ./ujjain_density_maps --epochs 400
```

5. **Count Crowds:**

```powershell
python test.py --checkpoint ./checkpoints/model_best.pth.tar --image_dir ./new_ujjain_images --output_dir ./crowd_counts
```

## Troubleshooting

### "No module named torch"

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### "CUDA out of memory"

- Use CPU: Add `--use_cuda False` to train.py
- Or reduce image resolution

### "Ground truth not found"

- Check annotation file format (.mat files)
- Ensure filenames match between images and annotations

## Next Steps

1. ✅ Run `demo.py` to verify everything works
2. ✅ Download ShanghaiTech dataset or prepare your own
3. ✅ Train the model (takes several hours on GPU)
4. ✅ Test on new images
5. ✅ Fine-tune on Ujjain-specific data if needed

## Resources

- **Original Paper:** https://arxiv.org/abs/1802.10062
- **Reference Code:** https://github.com/leeyeehoo/CSRNet-pytorch
- **ShanghaiTech Dataset:** https://drive.google.com/open?id=16dhJn7k4FWVwByRsQAEpl9lwjuV03jVI

## Pre-trained Models

You can download pre-trained models:

- ShanghaiA: https://drive.google.com/open?id=1Z-atzS5Y2pOd-nEWqZRVBDMYJDreGWHH
- ShanghaiB: https://drive.google.com/open?id=1zKn6YlLW3Z9ocgPbP99oz7r2nC7_TBXK

Load them:

```python
from test import CSRNetInference
model = CSRNetInference('path/to/checkpoint.pth.tar')
count, density_map = model.predict('image.jpg')
```

---

**Questions?** Check README.md for detailed documentation or review the code comments!
