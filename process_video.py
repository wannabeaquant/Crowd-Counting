"""
Video Processing Script for CSRNet Crowd Counting
Process video frames and count people in each frame
"""

import torch
import cv2
import numpy as np
from model import CSRNet
import torchvision.transforms.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import argparse


class VideoProcessor:
    def __init__(self, checkpoint_path=None, use_cuda=True):
        """
        Initialize video processor with CSRNet model
        
        Args:
            checkpoint_path: Path to trained model checkpoint (optional)
            use_cuda: Use CUDA if available
        """
        self.device = torch.device('cuda' if use_cuda and torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = CSRNet()
        self.model = self.model.to(self.device)
        
        # Load checkpoint if provided
        if checkpoint_path and os.path.isfile(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['state_dict'])
            print(f"✓ Loaded trained model from {checkpoint_path}")
        else:
            print("⚠ Warning: No checkpoint provided or file not found")
            print("⚠ Using randomly initialized weights (predictions will be inaccurate)")
            print("⚠ Please provide a trained model checkpoint for accurate results")
        
        self.model.eval()
    
    def preprocess_frame(self, frame):
        """
        Preprocess video frame for model input
        
        Args:
            frame: OpenCV frame (BGR format)
        
        Returns:
            tensor: Preprocessed frame tensor
        """
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        pil_img = Image.fromarray(frame_rgb)
        
        # Convert to tensor and normalize
        img_tensor = F.to_tensor(pil_img)
        img_tensor = F.normalize(img_tensor, mean=[0.485, 0.456, 0.406], 
                                std=[0.229, 0.224, 0.225])
        img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension
        
        return img_tensor
    
    def predict_frame(self, frame):
        """
        Predict crowd count for a single frame
        
        Args:
            frame: OpenCV frame
        
        Returns:
            count: Predicted crowd count
            density_map: Predicted density map
        """
        # Preprocess
        img_tensor = self.preprocess_frame(frame)
        img_tensor = img_tensor.to(self.device)
        
        # Predict
        with torch.no_grad():
            density_map = self.model(img_tensor)
        
        # Calculate count
        count = density_map.sum().item()
        
        return count, density_map.squeeze().cpu().numpy()
    
    def process_video(self, video_path, output_dir='video_results', 
                     sample_rate=1, save_frames=True, max_frames=None):
        """
        Process entire video and count people in each frame
        
        Args:
            video_path: Path to input video
            output_dir: Directory to save results
            sample_rate: Process every Nth frame (1 = all frames)
            save_frames: Whether to save annotated frames
            max_frames: Maximum number of frames to process (None = all)
        
        Returns:
            results: Dictionary with statistics
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return None
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"\n{'='*60}")
        print(f"Video Information:")
        print(f"  Path: {video_path}")
        print(f"  Total Frames: {total_frames}")
        print(f"  FPS: {fps:.2f}")
        print(f"  Resolution: {width}x{height}")
        print(f"  Duration: {total_frames/fps:.2f} seconds")
        print(f"{'='*60}\n")
        
        # Process frames
        frame_counts = []
        frame_numbers = []
        timestamps = []
        
        frames_to_process = min(max_frames, total_frames) if max_frames else total_frames
        frames_to_process = frames_to_process // sample_rate
        
        print(f"Processing {frames_to_process} frames (sample rate: {sample_rate})...\n")
        
        frame_idx = 0
        processed_count = 0
        
        pbar = tqdm(total=frames_to_process, desc="Processing frames")
        
        while cap.isOpened() and (max_frames is None or processed_count < max_frames):
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Process every Nth frame
            if frame_idx % sample_rate == 0:
                # Predict crowd count
                count, density_map = self.predict_frame(frame)
                
                # Store results
                frame_counts.append(count)
                frame_numbers.append(frame_idx)
                timestamps.append(frame_idx / fps)
                
                # Save annotated frame if requested
                if save_frames and processed_count % 10 == 0:  # Save every 10th processed frame
                    self._save_annotated_frame(frame, density_map, count, 
                                              frame_idx, output_dir)
                
                processed_count += 1
                pbar.update(1)
            
            frame_idx += 1
        
        pbar.close()
        cap.release()
        
        # Calculate statistics
        results = {
            'video_path': video_path,
            'total_frames': total_frames,
            'processed_frames': len(frame_counts),
            'fps': fps,
            'frame_counts': frame_counts,
            'frame_numbers': frame_numbers,
            'timestamps': timestamps,
            'total_count': sum(frame_counts),
            'average_count': np.mean(frame_counts),
            'max_count': max(frame_counts),
            'min_count': min(frame_counts),
            'std_count': np.std(frame_counts)
        }
        
        # Save results
        self._save_results(results, output_dir)
        
        # Create visualizations
        self._create_visualizations(results, output_dir)
        
        return results
    
    def _save_annotated_frame(self, frame, density_map, count, frame_idx, output_dir):
        """Save frame with density map overlay"""
        # Resize density map to match frame
        density_resized = cv2.resize(density_map, (frame.shape[1], frame.shape[0]))
        
        # Normalize for visualization
        density_norm = (density_resized - density_resized.min()) / (density_resized.max() - density_resized.min() + 1e-8)
        
        # Create heatmap
        heatmap = cv2.applyColorMap((density_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        
        # Overlay on frame
        overlay = cv2.addWeighted(frame, 0.6, heatmap, 0.4, 0)
        
        # Add text
        cv2.putText(overlay, f"Frame: {frame_idx}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(overlay, f"Count: {count:.0f}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Save
        save_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
        cv2.imwrite(save_path, overlay)
    
    def _save_results(self, results, output_dir):
        """Save results to JSON and CSV"""
        import json
        import csv
        
        # Save JSON summary
        json_path = os.path.join(output_dir, 'results_summary.json')
        with open(json_path, 'w') as f:
            # Convert numpy types to native Python types
            json_results = {
                k: v.tolist() if isinstance(v, np.ndarray) else 
                   float(v) if isinstance(v, (np.float32, np.float64)) else
                   int(v) if isinstance(v, (np.int32, np.int64)) else v
                for k, v in results.items()
            }
            json.dump(json_results, f, indent=4)
        
        # Save CSV with frame-by-frame data
        csv_path = os.path.join(output_dir, 'frame_counts.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Frame', 'Timestamp (s)', 'Count'])
            for frame_num, timestamp, count in zip(results['frame_numbers'], 
                                                   results['timestamps'], 
                                                   results['frame_counts']):
                writer.writerow([frame_num, f"{timestamp:.2f}", f"{count:.2f}"])
        
        print(f"\n✓ Results saved to {output_dir}")
    
    def _create_visualizations(self, results, output_dir):
        """Create visualization plots"""
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Plot 1: Count over time
        axes[0].plot(results['timestamps'], results['frame_counts'], 
                    linewidth=2, color='blue', alpha=0.7)
        axes[0].axhline(y=results['average_count'], color='red', 
                       linestyle='--', label=f'Average: {results["average_count"]:.2f}')
        axes[0].set_xlabel('Time (seconds)', fontsize=12)
        axes[0].set_ylabel('Crowd Count', fontsize=12)
        axes[0].set_title('Crowd Count Over Time', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # Plot 2: Histogram of counts
        axes[1].hist(results['frame_counts'], bins=30, color='skyblue', 
                    edgecolor='black', alpha=0.7)
        axes[1].axvline(x=results['average_count'], color='red', 
                       linestyle='--', linewidth=2, label=f'Mean: {results["average_count"]:.2f}')
        axes[1].set_xlabel('Crowd Count', fontsize=12)
        axes[1].set_ylabel('Frequency', fontsize=12)
        axes[1].set_title('Distribution of Crowd Counts', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(output_dir, 'crowd_analysis.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Visualizations saved to {plot_path}")


def main():
    parser = argparse.ArgumentParser(description='Process video with CSRNet')
    
    parser.add_argument('--video', type=str, default='data.mp4',
                       help='Path to input video')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='video_results',
                       help='Directory to save results')
    parser.add_argument('--sample_rate', type=int, default=30,
                       help='Process every Nth frame (default: 30)')
    parser.add_argument('--max_frames', type=int, default=None,
                       help='Maximum number of frames to process')
    parser.add_argument('--save_frames', action='store_true', default=True,
                       help='Save annotated frames')
    parser.add_argument('--use_cuda', action='store_true', default=True,
                       help='Use CUDA if available')
    
    args = parser.parse_args()
    
    # Check if video exists
    if not os.path.isfile(args.video):
        print(f"Error: Video file not found: {args.video}")
        return
    
    # Initialize processor
    processor = VideoProcessor(args.checkpoint, args.use_cuda)
    
    # Process video
    results = processor.process_video(
        args.video,
        output_dir=args.output_dir,
        sample_rate=args.sample_rate,
        save_frames=args.save_frames,
        max_frames=args.max_frames
    )
    
    if results:
        # Print summary
        print(f"\n{'='*60}")
        print(f"CROWD COUNTING RESULTS")
        print(f"{'='*60}")
        print(f"Video: {results['video_path']}")
        print(f"Processed Frames: {results['processed_frames']} / {results['total_frames']}")
        print(f"\n📊 STATISTICS:")
        print(f"  Total Count (sum): {results['total_count']:.0f}")
        print(f"  Average Count per Frame: {results['average_count']:.2f}")
        print(f"  Maximum Count: {results['max_count']:.2f}")
        print(f"  Minimum Count: {results['min_count']:.2f}")
        print(f"  Standard Deviation: {results['std_count']:.2f}")
        print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
