"""
Utility functions for CSRNet training and evaluation
"""

import torch
import shutil
import numpy as np
import os


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    """
    Save model checkpoint
    
    Args:
        state: Dictionary containing model state
        is_best: Boolean indicating if this is the best model so far
        filename: Checkpoint filename
    """
    torch.save(state, filename)
    if is_best:
        directory = os.path.dirname(filename)
        best_filename = os.path.join(directory, 'model_best.pth.tar')
        shutil.copyfile(filename, best_filename)
        print(f'Best model saved to {best_filename}')


def load_checkpoint(model, checkpoint_path, optimizer=None):
    """
    Load model checkpoint
    
    Args:
        model: Model to load weights into
        checkpoint_path: Path to checkpoint file
        optimizer: Optional optimizer to load state into
    
    Returns:
        epoch: Epoch number from checkpoint
    """
    if os.path.isfile(checkpoint_path):
        print(f"Loading checkpoint '{checkpoint_path}'")
        checkpoint = torch.load(checkpoint_path)
        
        model.load_state_dict(checkpoint['state_dict'])
        
        epoch = checkpoint.get('epoch', 0)
        best_mae = checkpoint.get('best_mae', None)
        
        if optimizer and 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
        
        print(f"Loaded checkpoint (epoch {epoch})")
        if best_mae:
            print(f"Best MAE: {best_mae:.2f}")
        
        return epoch
    else:
        print(f"No checkpoint found at '{checkpoint_path}'")
        return 0


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def calculate_mae(predicted, target):
    """
    Calculate Mean Absolute Error
    
    Args:
        predicted: Predicted density map
        target: Ground truth density map
    
    Returns:
        mae: Mean absolute error
    """
    mae = np.abs(predicted.sum() - target.sum())
    return mae


def calculate_mse(predicted, target):
    """
    Calculate Mean Squared Error
    
    Args:
        predicted: Predicted density map
        target: Ground truth density map
    
    Returns:
        mse: Mean squared error
    """
    mse = np.square(predicted.sum() - target.sum())
    return mse


def save_results(predictions, targets, save_dir):
    """
    Save prediction results
    
    Args:
        predictions: List of predicted counts
        targets: List of ground truth counts
        save_dir: Directory to save results
    """
    os.makedirs(save_dir, exist_ok=True)
    
    results = {
        'predictions': predictions,
        'targets': targets,
        'mae': np.mean(np.abs(np.array(predictions) - np.array(targets))),
        'mse': np.sqrt(np.mean(np.square(np.array(predictions) - np.array(targets))))
    }
    
    import json
    with open(os.path.join(save_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"Results saved to {save_dir}")
    print(f"MAE: {results['mae']:.2f}")
    print(f"MSE: {results['mse']:.2f}")


def visualize_results(img, density_map, predicted_count, true_count=None):
    """
    Visualize prediction results
    
    Args:
        img: Input image (numpy array or tensor)
        density_map: Predicted density map
        predicted_count: Predicted count
        true_count: Ground truth count (optional)
    """
    import matplotlib.pyplot as plt
    
    if torch.is_tensor(img):
        img = img.cpu().numpy()
        if img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))
        # Denormalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)
    
    if torch.is_tensor(density_map):
        density_map = density_map.cpu().numpy().squeeze()
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Original image
    axes[0].imshow(img)
    title = f'Original Image\nPredicted: {predicted_count:.0f}'
    if true_count is not None:
        title += f', True: {true_count:.0f}'
    axes[0].set_title(title, fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Density map
    im = axes[1].imshow(density_map, cmap='jet')
    axes[1].set_title('Predicted Density Map', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1])
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Test utilities
    print("Testing utility functions...")
    
    # Test AverageMeter
    meter = AverageMeter()
    for i in range(10):
        meter.update(i)
    print(f"Average: {meter.avg}")
    
    # Test MAE and MSE
    pred = np.array([10, 20, 30])
    target = np.array([12, 18, 32])
    print(f"MAE: {calculate_mae(pred, target)}")
    print(f"MSE: {calculate_mse(pred, target)}")
