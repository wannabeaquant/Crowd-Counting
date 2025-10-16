"""
Download and setup ShanghaiTech Part A pre-trained model for CSRNet
This script downloads the model and prepares it for inference
"""

import os
import requests
from tqdm import tqdm
import gdown


def download_from_google_drive(file_id, output_path):
    """
    Download file from Google Drive using gdown
    
    Args:
        file_id: Google Drive file ID
        output_path: Where to save the file
    """
    try:
        import gdown
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        url = f"https://drive.google.com/uc?id={file_id}"
        
        print(f"Downloading from Google Drive...")
        print(f"File ID: {file_id}")
        print(f"Saving to: {output_path}")
        print()
        
        gdown.download(url, output_path, quiet=False)
        
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
            print(f"\n✓ Download successful!")
            print(f"✓ File size: {file_size:.2f} MB")
            print(f"✓ Saved to: {output_path}")
            return True
        else:
            print("\n❌ Download failed!")
            return False
            
    except ImportError:
        print("❌ Error: 'gdown' package not installed")
        print("\nPlease install it with:")
        print("  pip install gdown")
        return False
    except Exception as e:
        print(f"❌ Error during download: {e}")
        return False


def manual_download_instructions(file_id, output_path):
    """
    Provide manual download instructions if automatic download fails
    """
    print("\n" + "="*60)
    print("MANUAL DOWNLOAD INSTRUCTIONS")
    print("="*60)
    print("\nIf automatic download doesn't work, follow these steps:")
    print("\n1. Open this link in your browser:")
    print(f"   https://drive.google.com/open?id={file_id}")
    print("\n2. Click 'Download' button")
    print("\n3. Save the file to this location:")
    print(f"   {os.path.abspath(output_path)}")
    print("\n4. Make sure the file is named: model_best.pth.tar")
    print("="*60)


def verify_model(model_path):
    """
    Verify the downloaded model can be loaded
    """
    print("\nVerifying model...")
    
    try:
        import torch
        
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        
        print("✓ Model file is valid!")
        
        if 'state_dict' in checkpoint:
            print("✓ Model contains state_dict")
            num_params = len(checkpoint['state_dict'])
            print(f"✓ Number of parameter tensors: {num_params}")
        
        if 'epoch' in checkpoint:
            print(f"✓ Trained for {checkpoint['epoch']} epochs")
        
        if 'best_mae' in checkpoint:
            print(f"✓ Best MAE: {checkpoint['best_mae']:.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error verifying model: {e}")
        return False


def main():
    print("="*60)
    print("ShanghaiTech Part A Model Downloader")
    print("="*60)
    print("\nThis will download the pre-trained CSRNet model")
    print("for ShanghaiTech Part A dataset (MAE: 66.4)")
    print()
    
    # Model details
    file_id = "1Z-atzS5Y2pOd-nEWqZRVBDMYJDreGWHH"
    output_dir = "./checkpoints"
    output_path = os.path.join(output_dir, "shanghaitech_part_a.pth.tar")
    
    # Check if model already exists
    if os.path.exists(output_path):
        print(f"✓ Model already exists at: {output_path}")
        
        response = input("\nDo you want to re-download? (y/n): ").strip().lower()
        if response != 'y':
            print("\nUsing existing model.")
            
            # Verify existing model
            if verify_model(output_path):
                print("\n✓ Model is ready to use!")
                print(f"\nTo use it, run:")
                print(f"  python process_video.py --video data.mp4 --checkpoint {output_path}")
                return
            else:
                print("\n⚠ Existing model appears corrupted. Re-downloading...")
    
    # Try to install gdown if not available
    try:
        import gdown
    except ImportError:
        print("Installing 'gdown' package...")
        import subprocess
        try:
            subprocess.check_call(['pip', 'install', 'gdown', '-q'])
            print("✓ gdown installed successfully")
        except:
            print("⚠ Could not install gdown automatically")
            print("Please run: pip install gdown")
            manual_download_instructions(file_id, output_path)
            return
    
    # Download the model
    success = download_from_google_drive(file_id, output_path)
    
    if success:
        # Verify the downloaded model
        if verify_model(output_path):
            print("\n" + "="*60)
            print("✓ MODEL READY!")
            print("="*60)
            print(f"\nModel location: {os.path.abspath(output_path)}")
            print("\nTo count people in your video, run:")
            print(f"\n  python process_video.py --video data.mp4 --checkpoint {output_path}\n")
            print("Or for faster processing (every 30th frame):")
            print(f"\n  python process_video.py --video data.mp4 --checkpoint {output_path} --sample_rate 30\n")
            print("="*60)
        else:
            print("\n⚠ Model verification failed!")
            manual_download_instructions(file_id, output_path)
    else:
        manual_download_instructions(file_id, output_path)


if __name__ == '__main__':
    main()
