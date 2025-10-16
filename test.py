"""
Inference script for CSRNet
Test the trained model on new images and count people
"""

import torch
import torch.nn as nn
from model import CSRNet
from utils import load_checkpoint, visualize_results
import numpy as np
from PIL import Image
import torchvision.transforms.functional as F
import argparse
import os
import cv2


class CSRNetInference:
    def __init__(self, checkpoint_path, use_cuda=True):
        """
        Initialize CSRNet for inference
        
        Args:
            checkpoint_path: Path to trained model checkpoint
            use_cuda: Use CUDA if available
        """
        self.device = torch.device('cuda' if use_cuda and torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = CSRNet()
        self.model = self.model.to(self.device)
        
        # Load checkpoint
        if os.path.isfile(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['state_dict'])
            print(f"Loaded checkpoint from {checkpoint_path}")
        else:
            print(f"Warning: No checkpoint found at {checkpoint_path}")
            print("Using randomly initialized weights")
        
        self.model.eval()
    
    def preprocess_image(self, img_path):
        """
        Preprocess image for model input
        
        Args:
            img_path: Path to image file
        
        Returns:
            img_tensor: Preprocessed image tensor
            original_img: Original PIL image
        """
        img = Image.open(img_path).convert('RGB')
        original_img = img.copy()
        
        # Convert to tensor and normalize
        img_tensor = F.to_tensor(img)
        img_tensor = F.normalize(img_tensor, mean=[0.485, 0.456, 0.406], 
                                std=[0.229, 0.224, 0.225])
        img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension
        
        return img_tensor, original_img
    
    def predict(self, img_path, visualize=True):
        """
        Predict crowd count for an image
        
        Args:
            img_path: Path to image file
            visualize: Whether to visualize results
        
        Returns:
            count: Predicted crowd count
            density_map: Predicted density map
        """
        # Preprocess image
        img_tensor, original_img = self.preprocess_image(img_path)
        img_tensor = img_tensor.to(self.device)
        
        # Predict
        with torch.no_grad():
            density_map = self.model(img_tensor)
        
        # Calculate count
        count = density_map.sum().item()
        
        # Visualize if requested
        if visualize:
            visualize_results(img_tensor.squeeze(0), density_map.squeeze(0), 
                            count, true_count=None)
        
        return count, density_map.squeeze(0).cpu().numpy()
    
    def predict_batch(self, img_paths, save_results=True, output_dir='results'):
        """
        Predict crowd count for multiple images
        
        Args:
            img_paths: List of image paths
            save_results: Whether to save results
            output_dir: Directory to save results
        
        Returns:
            results: Dictionary with predictions
        """
        results = []
        
        os.makedirs(output_dir, exist_ok=True)
        
        for i, img_path in enumerate(img_paths):
            print(f"\nProcessing {i+1}/{len(img_paths)}: {os.path.basename(img_path)}")
            
            try:
                count, density_map = self.predict(img_path, visualize=False)
                
                result = {
                    'image': os.path.basename(img_path),
                    'predicted_count': count
                }
                results.append(result)
                
                print(f"Predicted count: {count:.2f}")
                
                # Save density map
                if save_results:
                    save_path = os.path.join(output_dir, 
                                           f"{os.path.splitext(os.path.basename(img_path))[0]}_density.npy")
                    np.save(save_path, density_map)
                    
                    # Save visualization
                    self._save_visualization(img_path, density_map, count, output_dir)
            
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        
        # Save results summary
        if save_results:
            import json
            with open(os.path.join(output_dir, 'predictions.json'), 'w') as f:
                json.dump(results, f, indent=4)
            print(f"\nResults saved to {output_dir}")
        
        return results
    
    def _save_visualization(self, img_path, density_map, count, output_dir):
        """Save visualization of prediction"""
        import matplotlib.pyplot as plt
        
        img = Image.open(img_path).convert('RGB')
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Original image
        axes[0].imshow(img)
        axes[0].set_title(f'Original Image\nPredicted Count: {count:.0f}', 
                         fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Density map
        im = axes[1].imshow(density_map, cmap='jet')
        axes[1].set_title('Predicted Density Map', fontsize=12, fontweight='bold')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1])
        
        plt.tight_layout()
        
        save_path = os.path.join(output_dir, 
                                f"{os.path.splitext(os.path.basename(img_path))[0]}_result.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='CSRNet Inference')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to a single image')
    parser.add_argument('--image_dir', type=str, default=None,
                       help='Path to directory containing images')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Directory to save results')
    parser.add_argument('--use_cuda', action='store_true', default=True,
                       help='Use CUDA if available')
    parser.add_argument('--visualize', action='store_true', default=False,
                       help='Visualize results')
    
    args = parser.parse_args()
    
    # Initialize model
    inferencer = CSRNetInference(args.checkpoint, args.use_cuda)
    
    # Process images
    if args.image:
        # Single image
        print(f"Processing single image: {args.image}")
        count, density_map = inferencer.predict(args.image, visualize=args.visualize)
        print(f"\nPredicted crowd count: {count:.2f}")
    
    elif args.image_dir:
        # Multiple images
        print(f"Processing images from: {args.image_dir}")
        img_paths = [os.path.join(args.image_dir, f) for f in os.listdir(args.image_dir)
                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not img_paths:
            print("No images found in directory")
            return
        
        results = inferencer.predict_batch(img_paths, save_results=True, 
                                          output_dir=args.output_dir)
        
        # Print summary
        total_count = sum([r['predicted_count'] for r in results])
        avg_count = total_count / len(results)
        print(f"\n{'='*50}")
        print(f"Processed {len(results)} images")
        print(f"Total predicted count: {total_count:.2f}")
        print(f"Average count per image: {avg_count:.2f}")
        print(f"{'='*50}")
    
    else:
        print("Please provide either --image or --image_dir")


if __name__ == '__main__':
    main()
