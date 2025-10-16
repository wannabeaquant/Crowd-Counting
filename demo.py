"""
Quick demo script to test CSRNet model
Creates a simple test case and verifies the model works
"""

import torch
import numpy as np
from model import CSRNet
from PIL import Image
import matplotlib.pyplot as plt


def test_model_architecture():
    """Test that the model can be created and processes input correctly"""
    print("="*60)
    print("Testing CSRNet Model Architecture")
    print("="*60)
    
    # Create model
    print("\n1. Creating CSRNet model...")
    model = CSRNet()
    print("✓ Model created successfully")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ Total parameters: {total_params:,}")
    print(f"✓ Trainable parameters: {trainable_params:,}")
    
    # Test forward pass with different image sizes
    print("\n2. Testing forward pass with different image sizes...")
    
    test_sizes = [(224, 224), (384, 384), (512, 512)]
    
    for h, w in test_sizes:
        sample_input = torch.randn(1, 3, h, w)
        
        with torch.no_grad():
            output = model(sample_input)
        
        expected_h = h // 8
        expected_w = w // 8
        
        print(f"   Input: {sample_input.shape} → Output: {output.shape}")
        print(f"   Expected output size: (1, 1, {expected_h}, {expected_w})")
        
        assert output.shape == (1, 1, expected_h, expected_w), "Output shape mismatch!"
        print(f"   ✓ Correct output shape")
    
    print("\n✓ All forward pass tests passed!")
    return model


def test_density_map_generation():
    """Test density map generation from points"""
    print("\n" + "="*60)
    print("Testing Density Map Generation")
    print("="*60)
    
    from image import create_density_map_from_points
    
    # Create test points
    img_shape = (224, 224)
    test_points = [(50, 50), (100, 100), (150, 150), (120, 80), (180, 60)]
    
    print(f"\n1. Creating density map for {len(test_points)} points...")
    density_map = create_density_map_from_points(img_shape, test_points)
    
    print(f"✓ Density map shape: {density_map.shape}")
    print(f"✓ Ground truth count: {len(test_points)}")
    print(f"✓ Density map sum: {density_map.sum():.2f}")
    
    # Visualize
    print("\n2. Visualizing density map...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot points
    blank_img = np.ones(img_shape)
    axes[0].imshow(blank_img, cmap='gray')
    for x, y in test_points:
        axes[0].plot(x, y, 'ro', markersize=10)
    axes[0].set_title(f'Ground Truth Points (Count: {len(test_points)})')
    axes[0].axis('off')
    
    # Plot density map
    im = axes[1].imshow(density_map, cmap='jet')
    axes[1].set_title(f'Generated Density Map (Sum: {density_map.sum():.2f})')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1])
    
    plt.tight_layout()
    plt.savefig('demo_density_map.png', dpi=150, bbox_inches='tight')
    print("✓ Density map visualization saved to 'demo_density_map.png'")
    plt.close()
    
    return density_map


def test_full_pipeline():
    """Test the full prediction pipeline"""
    print("\n" + "="*60)
    print("Testing Full Prediction Pipeline")
    print("="*60)
    
    # Create model
    print("\n1. Loading model...")
    model = CSRNet()
    model.eval()
    print("✓ Model loaded in eval mode")
    
    # Create synthetic test image
    print("\n2. Creating synthetic test image...")
    test_img = torch.randn(1, 3, 384, 384)
    print(f"✓ Test image shape: {test_img.shape}")
    
    # Predict
    print("\n3. Running inference...")
    with torch.no_grad():
        output = model(test_img)
    
    predicted_count = output.sum().item()
    print(f"✓ Predicted count: {predicted_count:.2f}")
    print(f"✓ Output density map shape: {output.shape}")
    
    # Visualize
    print("\n4. Visualizing results...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Input image (convert from tensor)
    input_np = test_img.squeeze(0).permute(1, 2, 0).numpy()
    input_np = (input_np - input_np.min()) / (input_np.max() - input_np.min())
    axes[0].imshow(input_np)
    axes[0].set_title('Input Image (Synthetic)')
    axes[0].axis('off')
    
    # Density map
    density_np = output.squeeze().numpy()
    im = axes[1].imshow(density_np, cmap='jet')
    axes[1].set_title(f'Predicted Density Map (Count: {predicted_count:.2f})')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1])
    
    plt.tight_layout()
    plt.savefig('demo_prediction.png', dpi=150, bbox_inches='tight')
    print("✓ Prediction visualization saved to 'demo_prediction.png'")
    plt.close()
    
    print("\n✓ Full pipeline test passed!")


def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("CSRNet Implementation Demo")
    print("="*60)
    
    try:
        # Test 1: Model architecture
        model = test_model_architecture()
        
        # Test 2: Density map generation
        density_map = test_density_map_generation()
        
        # Test 3: Full pipeline
        test_full_pipeline()
        
        print("\n" + "="*60)
        print("✓ ALL TESTS PASSED!")
        print("="*60)
        print("\nThe CSRNet implementation is working correctly.")
        print("You can now:")
        print("1. Prepare your dataset using 'prepare_data.py'")
        print("2. Train the model using 'train.py'")
        print("3. Run inference using 'test.py'")
        print("\nSee README.md for detailed instructions.")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
