"""
Simple Video Crowd Counter - Lightweight version
Counts people in video frames using a basic approach
"""

import cv2
import numpy as np
import os
from tqdm import tqdm
import json


def count_people_basic(frame):
    """
    Basic people counting using background subtraction and contour detection
    This is a simple heuristic approach (not deep learning)
    """
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Detect edges
    edges = cv2.Canny(blurred, 50, 150)
    
    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours by size (approximate person size)
    min_area = 500
    max_area = 50000
    
    people_count = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area < area < max_area:
            people_count += 1
    
    return people_count


def process_video_simple(video_path='data.mp4', output_dir='video_results', sample_rate=30):
    """
    Process video and count people using basic computer vision
    """
    print("="*60)
    print("Simple Video Crowd Counter")
    print("="*60)
    print("\n⚠ Note: This uses basic computer vision (not deep learning)")
    print("⚠ For accurate results, you need to train CSRNet or use a pre-trained model")
    print("="*60 + "\n")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Open video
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
    
    print(f"Video Information:")
    print(f"  File: {video_path}")
    print(f"  Total Frames: {total_frames}")
    print(f"  FPS: {fps:.2f}")
    print(f"  Resolution: {width}x{height}")
    print(f"  Duration: {duration:.2f} seconds")
    print(f"\nProcessing every {sample_rate} frames...")
    print()
    
    # Process frames
    frame_counts = []
    frame_numbers = []
    timestamps = []
    
    frame_idx = 0
    processed_count = 0
    
    frames_to_process = total_frames // sample_rate
    pbar = tqdm(total=frames_to_process, desc="Processing")
    
    # Create video writer for output
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_video_path = os.path.join(output_dir, 'output_video.mp4')
    out = cv2.VideoWriter(output_video_path, fourcc, fps/sample_rate, (width, height))
    
    while cap.isOpened():
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Process every Nth frame
        if frame_idx % sample_rate == 0:
            # Count people
            count = count_people_basic(frame)
            
            # Store results
            frame_counts.append(count)
            frame_numbers.append(frame_idx)
            timestamps.append(frame_idx / fps if fps > 0 else 0)
            
            # Annotate frame
            annotated = frame.copy()
            cv2.putText(annotated, f"Frame: {frame_idx}", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(annotated, f"Count: {count}", (20, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.putText(annotated, f"Time: {timestamps[-1]:.1f}s", (20, 140),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            
            # Write to output video
            out.write(annotated)
            
            # Save sample frames
            if processed_count % 10 == 0:
                frame_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
                cv2.imwrite(frame_path, annotated)
            
            processed_count += 1
            pbar.update(1)
        
        frame_idx += 1
    
    pbar.close()
    cap.release()
    out.release()
    
    if not frame_counts:
        print("\n❌ No frames were processed!")
        return None
    
    # Calculate statistics
    results = {
        'video_path': video_path,
        'total_frames': total_frames,
        'processed_frames': len(frame_counts),
        'fps': float(fps),
        'duration': duration,
        'sample_rate': sample_rate,
        'frame_counts': frame_counts,
        'frame_numbers': frame_numbers,
        'timestamps': timestamps,
        'total_count': int(sum(frame_counts)),
        'average_count': float(np.mean(frame_counts)),
        'max_count': int(max(frame_counts)),
        'min_count': int(min(frame_counts)),
        'std_count': float(np.std(frame_counts))
    }
    
    # Save results as JSON
    json_path = os.path.join(output_dir, 'results.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    # Save CSV
    csv_path = os.path.join(output_dir, 'frame_counts.csv')
    with open(csv_path, 'w') as f:
        f.write('Frame,Timestamp(s),Count\n')
        for fn, ts, cnt in zip(frame_numbers, timestamps, frame_counts):
            f.write(f'{fn},{ts:.2f},{cnt}\n')
    
    # Create plots if matplotlib is available
    try:
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Plot 1: Count over time
        axes[0].plot(timestamps, frame_counts, linewidth=2, color='blue', alpha=0.7, marker='o')
        axes[0].axhline(y=results['average_count'], color='red', 
                       linestyle='--', linewidth=2, label=f'Average: {results["average_count"]:.1f}')
        axes[0].set_xlabel('Time (seconds)', fontsize=12)
        axes[0].set_ylabel('Crowd Count', fontsize=12)
        axes[0].set_title('Crowd Count Over Time', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # Plot 2: Histogram
        axes[1].hist(frame_counts, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
        axes[1].axvline(x=results['average_count'], color='red', 
                       linestyle='--', linewidth=2, label=f'Mean: {results["average_count"]:.1f}')
        axes[1].set_xlabel('Crowd Count', fontsize=12)
        axes[1].set_ylabel('Frequency', fontsize=12)
        axes[1].set_title('Distribution of Crowd Counts', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(output_dir, 'analysis.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Plots saved to {plot_path}")
    except:
        print("\n⚠ Could not create plots (matplotlib not available)")
    
    return results


if __name__ == '__main__':
    # Process the video
    results = process_video_simple('data.mp4', 'video_results', sample_rate=30)
    
    if results:
        # Print results
        print("\n" + "="*60)
        print("📊 CROWD COUNTING RESULTS")
        print("="*60)
        print(f"Video: {results['video_path']}")
        print(f"Processed: {results['processed_frames']} frames (of {results['total_frames']})")
        print(f"Duration: {results['duration']:.2f} seconds")
        print(f"\n{'='*60}")
        print("STATISTICS:")
        print(f"{'='*60}")
        print(f"  Total Count (sum of all frames): {results['total_count']}")
        print(f"  Average Count per Frame: {results['average_count']:.2f}")
        print(f"  Maximum Count: {results['max_count']}")
        print(f"  Minimum Count: {results['min_count']}")
        print(f"  Standard Deviation: {results['std_count']:.2f}")
        print(f"{'='*60}")
        print(f"\n✓ Results saved to './video_results/'")
        print(f"✓ Annotated video: './video_results/output_video.mp4'")
        print(f"✓ Data files: results.json, frame_counts.csv")
        print("="*60)
