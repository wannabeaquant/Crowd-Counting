"""
Image processing utilities for CSRNet
Handles density map generation using Gaussian kernels
"""

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
import scipy.spatial


def gaussian_filter_density(gt):
    """
    Generate density map using Gaussian filter
    
    Args:
        gt: Ground truth point annotations (N x 2 array of [x, y] coordinates)
    
    Returns:
        density: Density map as numpy array
    """
    density = np.zeros(gt.shape, dtype=np.float32)
    gt_count = np.count_nonzero(gt)
    
    if gt_count == 0:
        return density
    
    # Fixed sigma for Gaussian kernel
    pts = np.array(list(zip(np.nonzero(gt)[1], np.nonzero(gt)[0])))
    leafsize = 2048
    
    # Build KDTree for finding nearest neighbors
    tree = scipy.spatial.KDTree(pts.copy(), leafsize=leafsize)
    distances, locations = tree.query(pts, k=4)
    
    for i, pt in enumerate(pts):
        pt2d = np.zeros(gt.shape, dtype=np.float32)
        pt2d[pt[1], pt[0]] = 1.
        
        if gt_count > 1:
            sigma = (distances[i][1] + distances[i][2] + distances[i][3]) * 0.1
        else:
            sigma = np.average(np.array(gt.shape)) / 2. / 2.  # case: 1 point
        
        # Ensure minimum sigma
        sigma = max(sigma, 1.0)
        density += gaussian_filter(pt2d, sigma, mode='constant')
    
    return density


def load_image(img_path):
    """Load and preprocess image"""
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def save_density_map(density_map, save_path):
    """Save density map as numpy array"""
    np.save(save_path, density_map)


def create_density_map_from_points(img_shape, points):
    """
    Create density map from point annotations
    
    Args:
        img_shape: Tuple (height, width)
        points: List of (x, y) coordinates
    
    Returns:
        density_map: Generated density map
    """
    density_map = np.zeros(img_shape, dtype=np.float32)
    
    for point in points:
        x, y = int(point[0]), int(point[1])
        if 0 <= y < img_shape[0] and 0 <= x < img_shape[1]:
            density_map[y, x] = 1
    
    # Apply Gaussian filter
    density_map = gaussian_filter_density(density_map)
    
    return density_map


def visualize_density_map(density_map):
    """
    Visualize density map using matplotlib
    
    Args:
        density_map: Density map to visualize
    """
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(10, 8))
    plt.imshow(density_map, cmap='jet')
    plt.colorbar()
    plt.title(f'Density Map (Count: {density_map.sum():.2f})')
    plt.show()


if __name__ == "__main__":
    # Test density map generation
    img_shape = (224, 224)
    test_points = [(50, 50), (100, 100), (150, 150), (120, 80)]
    
    density_map = create_density_map_from_points(img_shape, test_points)
    print(f"Generated density map with count: {density_map.sum():.2f}")
    visualize_density_map(density_map)
