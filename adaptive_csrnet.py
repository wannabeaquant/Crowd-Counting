"""
Hybrid Motion-Aware + Periodic Frame Sampling for CSRNet
Adaptive frame selection based on crowd density and movement patterns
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


class AdaptiveCSRNetProcessor:
    def __init__(self, checkpoint_path, use_cuda=True):
        """
        Initialize adaptive CSRNet processor with motion detection
        
        Args:
            checkpoint_path: Path to trained model checkpoint
            use_cuda: Use CUDA if available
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
            print(f"❌ Error: Checkpoint not found at {checkpoint_path}")
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        self.model.eval()
        
        # For motion detection
        self.prev_gray = None
        
    def calculate_optical_flow(self, frame):
        """
        Calculate optical flow magnitude to detect motion
        
        Args:
            frame: Current frame (BGR)
        
        Returns:
            flow_magnitude: Average flow magnitude
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is None:
            self.prev_gray = gray
            return 0.0
        
        # Calculate optical flow using Farneback method
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        
        # Calculate magnitude
        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        flow_magnitude = np.mean(magnitude)
        
        self.prev_gray = gray
        
        return flow_magnitude
    
    def estimate_crowd_density(self, count, frame_area):
        """
        Estimate crowd density level
        
        Args:
            count: People count
            frame_area: Frame area in pixels
        
        Returns:
            density_level: 'sparse', 'moderate', 'dense', 'ultra_dense'
        """
        # People per square meter (approximate)
        density = count / (frame_area / 1000000)  # Rough conversion
        
        if density < 1:
            return 'sparse'
        elif density < 3:
            return 'moderate'
        elif density < 6:
            return 'dense'
        else:
            return 'ultra_dense'
    
    def preprocess_frame(self, frame):
        """Preprocess frame for CSRNet"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        
        img_tensor = F.to_tensor(pil_img)
        img_tensor = F.normalize(img_tensor, mean=[0.485, 0.456, 0.406], 
                                std=[0.229, 0.224, 0.225])
        img_tensor = img_tensor.unsqueeze(0)
        
        return img_tensor
    
    def predict_frame(self, frame):
        """Predict crowd count for a frame"""
        img_tensor = self.preprocess_frame(frame)
        img_tensor = img_tensor.to(self.device)
        
        with torch.no_grad():
            density_map = self.model(img_tensor)
        
        count = density_map.sum().item()
        
        return count, density_map.squeeze().cpu().numpy()
    
    def adaptive_process_video(self, video_path, output_dir='adaptive_results',
                               motion_threshold=2.0,
                               periodic_interval=5.0,
                               min_frame_gap=1.0,
                               save_frames=True):
        """
        Process video with adaptive frame selection
        
        Args:
            video_path: Path to input video
            output_dir: Output directory
            motion_threshold: Optical flow threshold for motion detection
            periodic_interval: Periodic sampling interval (seconds)
            min_frame_gap: Minimum gap between processed frames (seconds)
            save_frames: Whether to save annotated frames
        
        Returns:
            results: Dictionary with analysis results
        """
        os.makedirs(output_dir, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ Error: Could not open video {video_path}")
            return None
        
        # Video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0
        frame_area = width * height
        
        print(f"\n{'='*60}")
        print(f"ADAPTIVE CROWD COUNTING")
        print(f"{'='*60}")
        print(f"Video: {video_path}")
        print(f"Total Frames: {total_frames}")
        print(f"FPS: {fps:.2f}")
        print(f"Resolution: {width}x{height}")
        print(f"Duration: {duration:.2f} seconds")
        print(f"\nAdaptive Parameters:")
        print(f"  Motion Threshold: {motion_threshold}")
        print(f"  Periodic Interval: {periodic_interval}s")
        print(f"  Min Frame Gap: {min_frame_gap}s")
        print(f"{'='*60}\n")
        
        # Processing variables
        frame_idx = 0
        last_processed_time = -min_frame_gap
        last_periodic_time = 0
        
        frame_counts = []
        frame_numbers = []
        timestamps = []
        motion_values = []
        density_levels = []
        selection_reasons = []
        
        # For temporal smoothing
        count_history = []
        
        pbar = tqdm(total=total_frames, desc="Processing video")
        
        while cap.isOpened():
            ret, frame = cap.read()
            
            if not ret:
                break
            
            current_time = frame_idx / fps if fps > 0 else 0
            
            # Calculate optical flow
            flow_magnitude = self.calculate_optical_flow(frame)
            
            # Decide whether to process this frame
            should_process = False
            reason = ""
            
            # Check if enough time has passed since last processed frame
            time_since_last = current_time - last_processed_time
            
            # Rule 1: Motion-based selection
            if flow_magnitude > motion_threshold and time_since_last >= min_frame_gap:
                should_process = True
                reason = "motion"
            
            # Rule 2: Periodic fallback
            time_since_periodic = current_time - last_periodic_time
            if time_since_periodic >= periodic_interval:
                should_process = True
                reason = "periodic"
                last_periodic_time = current_time
            
            # Process frame if selected
            if should_process:
                count, density_map = self.predict_frame(frame)
                
                # Temporal smoothing using moving average
                count_history.append(count)
                if len(count_history) > 5:
                    count_history.pop(0)
                smoothed_count = np.mean(count_history)
                
                # Estimate density level
                density_level = self.estimate_crowd_density(smoothed_count, frame_area)
                
                # Store results
                frame_counts.append(smoothed_count)
                frame_numbers.append(frame_idx)
                timestamps.append(current_time)
                motion_values.append(flow_magnitude)
                density_levels.append(density_level)
                selection_reasons.append(reason)
                
                last_processed_time = current_time
                
                # Save annotated frame
                if save_frames and len(frame_counts) % 5 == 0:
                    self._save_annotated_frame(frame, density_map, smoothed_count,
                                              frame_idx, flow_magnitude, density_level,
                                              reason, output_dir)
                
                pbar.set_postfix({
                    'Processed': len(frame_counts),
                    'Count': f'{smoothed_count:.0f}',
                    'Density': density_level,
                    'Motion': f'{flow_magnitude:.1f}'
                })
            
            frame_idx += 1
            pbar.update(1)
        
        pbar.close()
        cap.release()
        
        if not frame_counts:
            print("❌ No frames were processed!")
            return None
        
        # Calculate statistics
        results = {
            'video_path': video_path,
            'total_frames': total_frames,
            'processed_frames': len(frame_counts),
            'processing_percentage': (len(frame_counts) / total_frames) * 100,
            'fps': float(fps),
            'duration': duration,
            'motion_threshold': motion_threshold,
            'periodic_interval': periodic_interval,
            'min_frame_gap': min_frame_gap,
            'frame_counts': [float(c) for c in frame_counts],
            'frame_numbers': frame_numbers,
            'timestamps': [float(t) for t in timestamps],
            'motion_values': [float(m) for m in motion_values],
            'density_levels': density_levels,
            'selection_reasons': selection_reasons,
            'total_count': float(sum(frame_counts)),
            'average_count': float(np.mean(frame_counts)),
            'max_count': float(max(frame_counts)),
            'min_count': float(min(frame_counts)),
            'std_count': float(np.std(frame_counts)),
            'motion_selected': selection_reasons.count('motion'),
            'periodic_selected': selection_reasons.count('periodic')
        }
        
        # Save results
        self._save_results(results, output_dir)
        self._create_visualizations(results, output_dir)
        
        return results
    
    def _save_annotated_frame(self, frame, density_map, count, frame_idx,
                            flow_magnitude, density_level, reason, output_dir):
        """Save annotated frame with density map overlay"""
        # Resize density map
        density_resized = cv2.resize(density_map, (frame.shape[1], frame.shape[0]))
        density_norm = (density_resized - density_resized.min()) / (density_resized.max() - density_resized.min() + 1e-8)
        
        heatmap = cv2.applyColorMap((density_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(frame, 0.6, heatmap, 0.4, 0)
        
        # Add annotations
        cv2.putText(overlay, f"Frame: {frame_idx}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(overlay, f"Count: {count:.0f}", (10, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(overlay, f"Density: {density_level}", (10, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(overlay, f"Motion: {flow_magnitude:.1f}", (10, 135),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 165, 0), 2)
        cv2.putText(overlay, f"Reason: {reason}", (10, 170),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 105, 180), 2)
        
        save_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
        cv2.imwrite(save_path, overlay)
    
    def _save_results(self, results, output_dir):
        """Save results to JSON and CSV"""
        import csv
        
        # JSON
        json_path = os.path.join(output_dir, 'adaptive_results.json')
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        # CSV
        csv_path = os.path.join(output_dir, 'frame_analysis.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Frame', 'Timestamp(s)', 'Count', 'Motion', 'Density', 'Reason'])
            for i in range(len(results['frame_numbers'])):
                writer.writerow([
                    results['frame_numbers'][i],
                    f"{results['timestamps'][i]:.2f}",
                    f"{results['frame_counts'][i]:.2f}",
                    f"{results['motion_values'][i]:.2f}",
                    results['density_levels'][i],
                    results['selection_reasons'][i]
                ])
        
        print(f"\n✓ Results saved to {output_dir}")
    
    def _create_visualizations(self, results, output_dir):
        """Create comprehensive visualization plots"""
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # Plot 1: Count over time
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(results['timestamps'], results['frame_counts'],
                linewidth=2, color='blue', alpha=0.7, marker='o', markersize=4)
        ax1.axhline(y=results['average_count'], color='red',
                   linestyle='--', linewidth=2, label=f'Average: {results["average_count"]:.0f}')
        ax1.set_xlabel('Time (seconds)', fontsize=11)
        ax1.set_ylabel('Crowd Count', fontsize=11)
        ax1.set_title('Adaptive Crowd Count Over Time', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Plot 2: Motion values
        ax2 = fig.add_subplot(gs[1, 0])
        colors = ['green' if r == 'motion' else 'orange' for r in results['selection_reasons']]
        ax2.scatter(results['timestamps'], results['motion_values'], c=colors, alpha=0.6, s=30)
        ax2.axhline(y=results['motion_threshold'], color='red',
                   linestyle='--', linewidth=2, label='Motion Threshold')
        ax2.set_xlabel('Time (seconds)', fontsize=11)
        ax2.set_ylabel('Motion Magnitude', fontsize=11)
        ax2.set_title('Optical Flow Motion Detection', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Selection reasons pie chart
        ax3 = fig.add_subplot(gs[1, 1])
        reasons = [results['motion_selected'], results['periodic_selected']]
        labels = [f'Motion\n({results["motion_selected"]})',
                 f'Periodic\n({results["periodic_selected"]})']
        ax3.pie(reasons, labels=labels, autopct='%1.1f%%',
               colors=['lightgreen', 'lightyellow'], startangle=90)
        ax3.set_title('Frame Selection Reasons', fontsize=12, fontweight='bold')
        
        # Plot 4: Density distribution
        ax4 = fig.add_subplot(gs[2, 0])
        ax4.hist(results['frame_counts'], bins=25, color='skyblue',
                edgecolor='black', alpha=0.7)
        ax4.axvline(x=results['average_count'], color='red',
                   linestyle='--', linewidth=2, label=f'Mean: {results["average_count"]:.0f}')
        ax4.set_xlabel('Crowd Count', fontsize=11)
        ax4.set_ylabel('Frequency', fontsize=11)
        ax4.set_title('Count Distribution', fontsize=12, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # Plot 5: Density levels over time
        ax5 = fig.add_subplot(gs[2, 1])
        density_colors = {'sparse': 'green', 'moderate': 'yellow',
                         'dense': 'orange', 'ultra_dense': 'red'}
        colors = [density_colors.get(d, 'blue') for d in results['density_levels']]
        ax5.scatter(results['timestamps'], results['frame_counts'],
                   c=colors, alpha=0.6, s=40)
        ax5.set_xlabel('Time (seconds)', fontsize=11)
        ax5.set_ylabel('Crowd Count', fontsize=11)
        ax5.set_title('Crowd Density Levels (Color-Coded)', fontsize=12, fontweight='bold')
        ax5.grid(True, alpha=0.3)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='green', label='Sparse'),
                          Patch(facecolor='yellow', label='Moderate'),
                          Patch(facecolor='orange', label='Dense'),
                          Patch(facecolor='red', label='Ultra Dense')]
        ax5.legend(handles=legend_elements, loc='upper right')
        
        plt.suptitle(f'Adaptive Crowd Counting Analysis\n{results["video_path"]}',
                    fontsize=14, fontweight='bold')
        
        plot_path = os.path.join(output_dir, 'adaptive_analysis.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Visualizations saved to {plot_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Adaptive CSRNet Crowd Counting')
    parser.add_argument('--video', type=str, required=True, help='Input video path')
    parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint')
    parser.add_argument('--output_dir', type=str, default='adaptive_results',
                       help='Output directory')
    parser.add_argument('--motion_threshold', type=float, default=2.0,
                       help='Motion detection threshold')
    parser.add_argument('--periodic_interval', type=float, default=5.0,
                       help='Periodic sampling interval (seconds)')
    parser.add_argument('--min_frame_gap', type=float, default=1.0,
                       help='Minimum gap between frames (seconds)')
    parser.add_argument('--use_cuda', action='store_true', default=True)
    
    args = parser.parse_args()
    
    # Initialize processor
    processor = AdaptiveCSRNetProcessor(args.checkpoint, args.use_cuda)
    
    # Process video adaptively
    results = processor.adaptive_process_video(
        args.video,
        output_dir=args.output_dir,
        motion_threshold=args.motion_threshold,
        periodic_interval=args.periodic_interval,
        min_frame_gap=args.min_frame_gap
    )
    
    if results:
        print(f"\n{'='*60}")
        print("ADAPTIVE CROWD COUNTING RESULTS")
        print(f"{'='*60}")
        print(f"Video: {results['video_path']}")
        print(f"Processed: {results['processed_frames']} / {results['total_frames']} frames")
        print(f"Processing: {results['processing_percentage']:.1f}%")
        print(f"\n📊 STATISTICS:")
        print(f"  Total Count: {results['total_count']:.0f}")
        print(f"  Average Count: {results['average_count']:.0f}")
        print(f"  Max Count: {results['max_count']:.0f}")
        print(f"  Min Count: {results['min_count']:.0f}")
        print(f"\n🎯 FRAME SELECTION:")
        print(f"  Motion-based: {results['motion_selected']} frames")
        print(f"  Periodic: {results['periodic_selected']} frames")
        print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
