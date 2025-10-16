"""
Self-Adaptive CSRNet with Automatic Sample Rate Calculation
The model intelligently determines the optimal frame sampling rate based on:
1. Crowd density (sparse vs ultra-dense)
2. Motion/movement speed
3. Scene changes
"""

import cv2
import numpy as np
import torch
from model import CSRNet
import torchvision.transforms.functional as F
from PIL import Image
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import json


class SelfAdaptiveCSRNet:
    def __init__(self, checkpoint_path, use_cuda=True):
        """
        Initialize self-adaptive CSRNet that auto-determines sample rate
        """
        self.device = torch.device('cuda' if use_cuda and torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load CSRNet model
        self.model = CSRNet()
        self.model = self.model.to(self.device)
        
        if os.path.isfile(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['state_dict'])
            print(f"✓ Loaded trained model from {checkpoint_path}")
        else:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        self.model.eval()
        
        # Auto-adaptive parameters
        self.prev_gray = None
        self.prev_count = None
        self.count_history = []
        self.motion_history = []
        
    def preprocess_frame(self, frame):
        """Preprocess frame for CSRNet"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        img_tensor = F.to_tensor(pil_img)
        img_tensor = F.normalize(img_tensor, mean=[0.485, 0.456, 0.406], 
                                std=[0.229, 0.224, 0.225])
        return img_tensor.unsqueeze(0)
    
    def predict_frame(self, frame):
        """Predict crowd count"""
        img_tensor = self.preprocess_frame(frame)
        img_tensor = img_tensor.to(self.device)
        
        with torch.no_grad():
            density_map = self.model(img_tensor)
        
        count = density_map.sum().item()
        return count, density_map.squeeze().cpu().numpy()
    
    def calculate_motion(self, frame):
        """Calculate optical flow motion magnitude"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is None:
            self.prev_gray = gray
            return 0.0
        
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        
        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        motion_magnitude = np.mean(magnitude)
        
        self.prev_gray = gray
        return motion_magnitude
    
    def determine_optimal_sample_rate(self, initial_frames=30, fps=30):
        """
        Automatically determine optimal sample rate by analyzing initial frames
        
        Strategy:
        - Sample first N frames to understand crowd density and movement
        - Ultra-dense + slow motion = Low sample rate (process fewer frames)
        - Sparse + fast motion = High sample rate (process more frames)
        
        Returns:
            optimal_sample_rate: Calculated optimal sample rate
            analysis: Dictionary with analysis details
        """
        cap = cv2.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            return 10, {}  # Default fallback
        
        print("\n🔍 Analyzing video to determine optimal sample rate...")
        
        counts = []
        motions = []
        
        for i in range(min(initial_frames, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))):
            ret, frame = cap.read()
            if not ret:
                break
            
            count, _ = self.predict_frame(frame)
            motion = self.calculate_motion(frame)
            
            counts.append(count)
            motions.append(motion)
        
        cap.release()
        
        # Calculate statistics
        avg_count = np.mean(counts)
        std_count = np.std(counts)
        avg_motion = np.mean(motions)
        max_count = max(counts)
        
        # Determine crowd density level
        if avg_count < 50:
            density_level = "very_sparse"
        elif avg_count < 150:
            density_level = "sparse"
        elif avg_count < 300:
            density_level = "moderate"
        elif avg_count < 600:
            density_level = "dense"
        else:
            density_level = "ultra_dense"
        
        # Determine movement speed
        if avg_motion < 1.0:
            movement_speed = "very_slow"
        elif avg_motion < 3.0:
            movement_speed = "slow"
        elif avg_motion < 6.0:
            movement_speed = "moderate"
        else:
            movement_speed = "fast"
        
        # Calculate optimal sample rate based on density and motion
        # Logic: Dense + Slow = Low sample rate (fewer frames needed)
        #        Sparse + Fast = High sample rate (more frames needed to catch movement)
        
        density_factors = {
            "very_sparse": 1.0,    # Need many frames
            "sparse": 2.0,
            "moderate": 5.0,
            "dense": 10.0,
            "ultra_dense": 2.0     # Dense but slow = few frames needed
        }
        
        motion_factors = {
            "very_slow": 3.0,      # Slow motion = fewer frames
            "slow": 2.0,
            "moderate": 1.5,
            "fast": 1.0            # Fast motion = more frames
        }
        
        base_sample_rate = density_factors[density_level] * motion_factors[movement_speed]
        
        # Adjust based on count stability (variance)
        if std_count / (avg_count + 1) < 0.2:  # Very stable
            base_sample_rate *= 1.5
        
        # Ensure reasonable bounds
        optimal_sample_rate = int(np.clip(base_sample_rate, 2, 60))
        
        analysis = {
            'avg_count': float(avg_count),
            'max_count': float(max_count),
            'std_count': float(std_count),
            'avg_motion': float(avg_motion),
            'density_level': density_level,
            'movement_speed': movement_speed,
            'optimal_sample_rate': optimal_sample_rate,
            'reasoning': self._explain_sample_rate(density_level, movement_speed, optimal_sample_rate)
        }
        
        print(f"\n{'='*60}")
        print("AUTO-ANALYSIS RESULTS")
        print(f"{'='*60}")
        print(f"Average Crowd Count: {avg_count:.0f} people/frame")
        print(f"Maximum Count: {max_count:.0f} people")
        print(f"Crowd Density: {density_level.upper()}")
        print(f"Movement Speed: {movement_speed.upper()}")
        print(f"Average Motion: {avg_motion:.2f}")
        print(f"\n✓ OPTIMAL SAMPLE RATE: {optimal_sample_rate}")
        print(f"  (Process 1 frame every {optimal_sample_rate} frames)")
        print(f"\n💡 Reasoning: {analysis['reasoning']}")
        print(f"{'='*60}\n")
        
        return optimal_sample_rate, analysis
    
    def _explain_sample_rate(self, density, movement, sample_rate):
        """Generate human-readable explanation for sample rate choice"""
        explanations = {
            ("ultra_dense", "very_slow"): "Ultra-dense crowd with minimal movement - few frames needed to avoid double-counting",
            ("ultra_dense", "slow"): "Very dense crowd moving slowly - moderate sampling to track flow without redundancy",
            ("dense", "slow"): "Dense crowd with slow movement - balanced sampling rate",
            ("moderate", "moderate"): "Moderate density and movement - standard sampling",
            ("sparse", "fast"): "Sparse crowd moving quickly - high sampling rate to capture all movement",
            ("very_sparse", "fast"): "Very sparse fast-moving crowd - maximum sampling to catch all people"
        }
        
        key = (density, movement)
        return explanations.get(key, f"Balanced approach for {density} crowd with {movement} movement")
    
    def process_video_auto(self, video_path, output_dir='auto_adaptive_results'):
        """
        Process video with automatically determined optimal sample rate
        """
        self.video_path = video_path
        os.makedirs(output_dir, exist_ok=True)
        
        # Step 1: Determine optimal sample rate
        optimal_sample_rate, analysis = self.determine_optimal_sample_rate()
        
        # Step 2: Process video with determined sample rate
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ Error: Could not open video {video_path}")
            return None
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"Processing video with optimal sample rate: {optimal_sample_rate}")
        print(f"Expected frames to process: {total_frames // optimal_sample_rate}\n")
        
        # Process frames
        frame_counts = []
        frame_numbers = []
        timestamps = []
        
        frame_idx = 0
        processed_count = 0
        
        pbar = tqdm(total=total_frames, desc="Processing")
        
        while cap.isOpened():
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Process every Nth frame based on optimal sample rate
            if frame_idx % optimal_sample_rate == 0:
                count, density_map = self.predict_frame(frame)
                
                # Apply temporal smoothing
                self.count_history.append(count)
                if len(self.count_history) > 5:
                    self.count_history.pop(0)
                smoothed_count = np.mean(self.count_history)
                
                frame_counts.append(smoothed_count)
                frame_numbers.append(frame_idx)
                timestamps.append(frame_idx / fps if fps > 0 else 0)
                
                # Save sample frames
                if processed_count % 10 == 0:
                    self._save_frame(frame, density_map, smoothed_count, 
                                   frame_idx, output_dir)
                
                processed_count += 1
            
            frame_idx += 1
            pbar.update(1)
        
        pbar.close()
        cap.release()
        
        # Calculate results
        results = {
            'video_path': video_path,
            'total_frames': total_frames,
            'processed_frames': len(frame_counts),
            'processing_percentage': (len(frame_counts) / total_frames) * 100,
            'fps': float(fps),
            'duration': duration,
            'auto_analysis': analysis,
            'optimal_sample_rate': optimal_sample_rate,
            'frame_counts': [float(c) for c in frame_counts],
            'frame_numbers': frame_numbers,
            'timestamps': [float(t) for t in timestamps],
            'total_count': float(sum(frame_counts)),
            'average_count': float(np.mean(frame_counts)),
            'max_count': float(max(frame_counts)),
            'min_count': float(min(frame_counts)),
            'std_count': float(np.std(frame_counts))
        }
        
        self._save_results(results, output_dir)
        self._create_visualizations(results, output_dir)
        
        return results
    
    def _save_frame(self, frame, density_map, count, frame_idx, output_dir):
        """Save annotated frame"""
        density_resized = cv2.resize(density_map, (frame.shape[1], frame.shape[0]))
        density_norm = (density_resized - density_resized.min()) / (density_resized.max() - density_resized.min() + 1e-8)
        
        heatmap = cv2.applyColorMap((density_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(frame, 0.6, heatmap, 0.4, 0)
        
        cv2.putText(overlay, f"Frame: {frame_idx}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(overlay, f"Count: {count:.0f}", (10, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(overlay, f"AUTO-ADAPTIVE", (10, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        save_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
        cv2.imwrite(save_path, overlay)
    
    def _save_results(self, results, output_dir):
        """Save results"""
        import csv
        
        json_path = os.path.join(output_dir, 'auto_adaptive_results.json')
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        csv_path = os.path.join(output_dir, 'frame_counts.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Frame', 'Timestamp(s)', 'Count'])
            for i in range(len(results['frame_numbers'])):
                writer.writerow([
                    results['frame_numbers'][i],
                    f"{results['timestamps'][i]:.2f}",
                    f"{results['frame_counts'][i]:.2f}"
                ])
        
        print(f"\n✓ Results saved to {output_dir}")
    
    def _create_visualizations(self, results, output_dir):
        """Create visualization plots"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: Count over time
        axes[0, 0].plot(results['timestamps'], results['frame_counts'],
                       linewidth=2, color='blue', alpha=0.7, marker='o', markersize=4)
        axes[0, 0].axhline(y=results['average_count'], color='red',
                          linestyle='--', linewidth=2, label=f'Avg: {results["average_count"]:.0f}')
        axes[0, 0].set_xlabel('Time (seconds)', fontsize=11)
        axes[0, 0].set_ylabel('Crowd Count', fontsize=11)
        axes[0, 0].set_title('Auto-Adaptive Crowd Count Over Time', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # Plot 2: Histogram
        axes[0, 1].hist(results['frame_counts'], bins=20, color='skyblue',
                       edgecolor='black', alpha=0.7)
        axes[0, 1].axvline(x=results['average_count'], color='red',
                          linestyle='--', linewidth=2)
        axes[0, 1].set_xlabel('Crowd Count', fontsize=11)
        axes[0, 1].set_ylabel('Frequency', fontsize=11)
        axes[0, 1].set_title('Count Distribution', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Analysis summary
        axes[1, 0].axis('off')
        analysis = results['auto_analysis']
        summary_text = f"""
AUTO-ANALYSIS SUMMARY

Crowd Density: {analysis['density_level'].upper()}
Movement Speed: {analysis['movement_speed'].upper()}
Average Count: {analysis['avg_count']:.0f} people
Average Motion: {analysis['avg_motion']:.2f}

OPTIMAL SAMPLE RATE: {analysis['optimal_sample_rate']}
(1 frame every {analysis['optimal_sample_rate']} frames)

Frames Processed: {results['processed_frames']}/{results['total_frames']}
Processing: {results['processing_percentage']:.1f}%

Total Count (sum): {results['total_count']:.0f}
Average per Frame: {results['average_count']:.0f}
        """
        axes[1, 0].text(0.1, 0.5, summary_text, fontsize=11, 
                       verticalalignment='center', family='monospace',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Plot 4: Processing efficiency
        labels = ['Processed', 'Skipped']
        sizes = [results['processed_frames'], 
                results['total_frames'] - results['processed_frames']]
        colors = ['lightgreen', 'lightcoral']
        axes[1, 1].pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                      startangle=90)
        axes[1, 1].set_title('Frame Processing Efficiency', fontsize=12, fontweight='bold')
        
        plt.suptitle(f'Self-Adaptive CSRNet Analysis\n{results["video_path"]}',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        plot_path = os.path.join(output_dir, 'auto_adaptive_analysis.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Visualizations saved to {plot_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Self-Adaptive CSRNet with Auto Sample Rate')
    parser.add_argument('--video', type=str, required=True, help='Input video path')
    parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint')
    parser.add_argument('--output_dir', type=str, default='auto_adaptive_results')
    parser.add_argument('--use_cuda', action='store_true', default=True)
    
    args = parser.parse_args()
    
    # Initialize self-adaptive processor
    processor = SelfAdaptiveCSRNet(args.checkpoint, args.use_cuda)
    
    # Process video with auto-determined sample rate
    results = processor.process_video_auto(args.video, args.output_dir)
    
    if results:
        print(f"\n{'='*60}")
        print("SELF-ADAPTIVE CROWD COUNTING RESULTS")
        print(f"{'='*60}")
        print(f"Video: {results['video_path']}")
        print(f"Optimal Sample Rate: {results['optimal_sample_rate']}")
        print(f"Processed: {results['processed_frames']} / {results['total_frames']} frames")
        print(f"Processing: {results['processing_percentage']:.1f}%")
        print(f"\n📊 STATISTICS:")
        print(f"  Total Count (sum): {results['total_count']:.0f}")
        print(f"  Average Count: {results['average_count']:.0f}")
        print(f"  Max Count: {results['max_count']:.0f}")
        print(f"  Min Count: {results['min_count']:.0f}")
        print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
