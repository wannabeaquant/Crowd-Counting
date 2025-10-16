# CSRNet - Crowd Counting Implementation

PyTorch implementation of **CSRNet** (Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes) for crowd counting.

Based on the paper: [CSRNet: Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes](https://arxiv.org/abs/1802.10062) (CVPR 2018)

## Features

- ✅ Complete CSRNet architecture with VGG16 frontend
- ✅ Training and inference scripts
- ✅ Data preparation utilities for custom datasets
- ✅ Support for ShanghaiTech dataset
- ✅ Visualization tools for density maps
- ✅ Pre-trained model loading
- ✅ Batch inference support

## Installation

1. **Clone or navigate to this directory**

2. **Install dependencies:**

```bash
pip install -r requirements.txt
```

3. **Download pre-trained VGG16 weights (automatic via torchvision)**

## Project Structure

```
.
├── model.py              # CSRNet model architecture
├── train.py             # Training script
├── test.py              # Inference script
├── dataset.py           # Dataset loader
├── image.py             # Image processing and density map generation
├── utils.py             # Utility functions
├── prepare_data.py      # Data preparation script
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Quick Start

### 1. Prepare Your Dataset

**Option A: Custom Dataset**

Organize your data:

```
data/
├── train/
│   ├── images/          # Training images
│   └── ground_truth/    # Annotations (.mat files with point coordinates)
└── test/
    ├── images/          # Test images
    └── ground_truth/    # Annotations
```

Generate density maps:

```bash
python prepare_data.py --img_root ./data/train/images --gt_root ./data/train/ground_truth --output_root ./data/train/density_maps
```

**Option B: ShanghaiTech Dataset**

Download the [ShanghaiTech dataset](https://drive.google.com/open?id=16dhJn7k4FWVwByRsQAEpl9lwjuV03jVI) and prepare:

```bash
python prepare_data.py --dataset shanghaitech --shanghai_root ./ShanghaiTech --part A
```

### 2. Train the Model

```bash
python train.py --train_img_root ./data/train/images --train_gt_root ./data/train/density_maps --val_img_root ./data/val/images --val_gt_root ./data/val/density_maps --epochs 400 --lr 1e-7
```

**Training parameters:**

- `--batch_size`: Batch size (default: 1)
- `--epochs`: Number of epochs (default: 400)
- `--lr`: Learning rate (default: 1e-7)
- `--save_dir`: Checkpoint directory (default: ./checkpoints)
- `--use_cuda`: Use GPU if available

### 3. Test the Model

**Single image:**

```bash
python test.py --checkpoint ./checkpoints/model_best.pth.tar --image ./test_image.jpg --visualize
```

**Multiple images:**

```bash
python test.py --checkpoint ./checkpoints/model_best.pth.tar --image_dir ./data/test/images --output_dir ./results
```

### 4. Use the Model for Inference

```python
from test import CSRNetInference

# Initialize model
inferencer = CSRNetInference('checkpoints/model_best.pth.tar')

# Predict on single image
count, density_map = inferencer.predict('test_image.jpg', visualize=True)
print(f"Predicted crowd count: {count:.2f}")

# Batch prediction
image_paths = ['img1.jpg', 'img2.jpg', 'img3.jpg']
results = inferencer.predict_batch(image_paths, save_results=True)
```

## Model Architecture

CSRNet consists of two main components:

1. **Frontend (VGG16):** Pre-trained VGG16 layers for feature extraction
2. **Backend:** Dilated convolutional layers to generate density maps

```
Input Image (3 x H x W)
    ↓
VGG16 Frontend (first 10 layers)
    ↓
Dilated Conv Backend
    ↓
Output Layer (Conv 1x1)
    ↓
Density Map (1 x H/8 x W/8)
```

## Ground Truth Generation

The ground truth density maps are generated using Gaussian kernels:

- Each person annotation (point) is convolved with a Gaussian kernel
- Kernel size is adaptive based on k-nearest neighbors
- The sum of the density map equals the total count

## Results

Expected performance on ShanghaiTech dataset:

- **Part A:** MAE ~66-68 (highly congested scenes)
- **Part B:** MAE ~10-11 (sparse crowds)

## Training Tips

1. **Learning Rate:** Start with 1e-7 for fine-tuning pre-trained weights
2. **Data Augmentation:** Random crop and flip are applied during training
3. **Batch Size:** Use batch size of 1 due to varying image sizes
4. **Epochs:** Train for 400+ epochs for best results
5. **GPU:** Training on GPU is highly recommended

## Visualization

The inference script provides:

- Original image with predicted count
- Density map heatmap visualization
- Saved results in PNG and numpy formats

## Citation

If you use this code for your research, please cite the original paper:

```bibtex
@inproceedings{li2018csrnet,
  title={CSRNet: Dilated convolutional neural networks for understanding the highly congested scenes},
  author={Li, Yuhong and Zhang, Xiaofan and Chen, Deming},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition},
  pages={1091--1100},
  year={2018}
}
```

## Common Issues

### CUDA Out of Memory

- Reduce batch size to 1
- Use smaller input images
- Enable gradient checkpointing

### Poor Convergence

- Check learning rate (try 1e-6 or 1e-8)
- Ensure density maps are properly generated
- Verify ground truth annotations

### Data Loading Errors

- Check file paths and formats
- Ensure annotations match image names
- Verify density maps are numpy arrays

## Resources

- [Original Paper](https://arxiv.org/abs/1802.10062)
- [GitHub Reference](https://github.com/leeyeehoo/CSRNet-pytorch)
- [ShanghaiTech Dataset](https://drive.google.com/open?id=16dhJn7k4FWVwByRsQAEpl9lwjuV03jVI)

## License

This implementation is for research and educational purposes.

## Contact

For questions and issues, please open an issue in the repository.
