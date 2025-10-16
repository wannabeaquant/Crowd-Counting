"""
Download pre-trained CSRNet model weights
"""

import os
import requests
from tqdm import tqdm


def download_file(url, output_path):
    """Download file with progress bar"""
    print(f"Downloading to {output_path}...")
    
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'wb') as f, tqdm(
        desc=output_path,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))
    
    print(f"✓ Downloaded successfully!")


def download_pretrained_model():
    """
    Download pre-trained CSRNet models from Google Drive
    """
    print("="*60)
    print("CSRNet Pre-trained Model Downloader")
    print("="*60)
    
    print("\nAvailable models:")
    print("1. ShanghaiTech Part A (MAE: 66.4) - Highly congested scenes")
    print("2. ShanghaiTech Part B (MAE: 10.6) - Sparse crowds")
    
    choice = input("\nSelect model (1 or 2): ").strip()
    
    if choice == "1":
        # Note: Direct download from Google Drive requires special handling
        file_id = "1Z-atzS5Y2pOd-nEWqZRVBDMYJDreGWHH"
        output_path = "./checkpoints/shanghaitech_part_a.pth.tar"
        model_name = "ShanghaiTech Part A"
    elif choice == "2":
        file_id = "1zKn6YlLW3Z9ocgPbP99oz7r2nC7_TBXK"
        output_path = "./checkpoints/shanghaitech_part_b.pth.tar"
        model_name = "ShanghaiTech Part B"
    else:
        print("Invalid choice")
        return
    
    print(f"\n⚠ Note: Automatic download from Google Drive may not work")
    print(f"Please manually download the model from:")
    print(f"https://drive.google.com/open?id={file_id}")
    print(f"\nAnd save it to: {output_path}")
    
    # Try using gdown if available
    try:
        import gdown
        print(f"\n✓ gdown is available. Attempting download...")
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, output_path, quiet=False)
        print(f"\n✓ {model_name} model downloaded successfully!")
    except ImportError:
        print("\n⚠ 'gdown' package not installed")
        print("Install it with: pip install gdown")
        print("Then run this script again")


if __name__ == '__main__':
    download_pretrained_model()
