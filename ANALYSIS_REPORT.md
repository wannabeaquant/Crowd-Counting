# Crowd Counting Results for data.mp4

## Video Analysis Summary

**Generated on:** October 8, 2025

---

## 📹 Video Information

- **File:** `data.mp4`
- **Total Frames:** 3,932 frames
- **Frame Rate:** 29.97 FPS
- **Resolution:** 1920 x 1080 (Full HD)
- **Duration:** 131.20 seconds (~2 minutes 11 seconds)
- **Processing:** Every 30th frame analyzed (132 frames total)

---

## 📊 Crowd Count Statistics

### Method Used: Basic Computer Vision

> ⚠️ **Note:** This uses edge detection and contour analysis, not deep learning.
> For accurate results with CSRNet, a trained model is required.

### Results:

| Metric                              | Value                   |
| ----------------------------------- | ----------------------- |
| **Total Count (Sum of all frames)** | **722 people**          |
| **Average Count per Frame**         | 5.47 people             |
| **Maximum Count**                   | 31 people (peak crowd)  |
| **Minimum Count**                   | 0 people (empty frames) |
| **Standard Deviation**              | 5.78 people             |

---

## 📈 Analysis Interpretation

### Overall Crowd Density:

- **Sparse to Moderate crowd** with an average of ~5-6 people visible per frame
- **Variability:** High standard deviation (5.78) indicates significant crowd fluctuations
- **Peak Activity:** Maximum crowd of 31 people detected in certain frames
- **Empty Periods:** Some frames show no detected people (0 count)

### Temporal Distribution:

- The video shows varying crowd levels over its 131-second duration
- Some sections have significantly higher activity than others
- Average crowd suggests this is not a highly congested scene

---

## 📁 Output Files

All results have been saved to `./video_results/`:

### Generated Files:

1. **`output_video.mp4`** - Annotated video with frame counts overlaid
2. **`results.json`** - Complete frame-by-frame data
3. **`frame_counts.csv`** - Spreadsheet-compatible data
4. **`analysis.png`** - Visualization charts:
   - Time series plot of crowd count over video duration
   - Histogram showing distribution of counts
5. **Sample frames** - Key frames saved as JPG images

---

## 🔍 Accuracy Considerations

### Current Method Limitations:

- ✅ **Fast processing** - No GPU required
- ⚠️ **Low accuracy** - Basic edge detection can miss people or count false positives
- ⚠️ **No person tracking** - Each frame analyzed independently
- ⚠️ **Occlusion issues** - Overlapping people may be counted as one

### For More Accurate Results:

You need to use the **CSRNet deep learning model** with one of these options:

#### Option 1: Use Pre-trained Model (Recommended)

```bash
# Install gdown for Google Drive downloads
pip install gdown

# Download pre-trained model
python download_model.py

# Run CSRNet inference
python process_video.py --video data.mp4 --checkpoint checkpoints/model_best.pth.tar --sample_rate 30
```

#### Option 2: Train on Custom Data

```bash
# Prepare your dataset with annotations
python prepare_data.py --img_root ./data/images --gt_root ./data/annotations

# Train CSRNet
python train.py --train_img_root ./data/images --train_gt_root ./data/density_maps --epochs 400

# Run inference
python test.py --checkpoint checkpoints/model_best.pth.tar --image_dir ./test_images
```

---

## 💡 Next Steps

### For Production Use:

1. **Download Pre-trained Weights**

   - ShanghaiTech Part A: [Google Drive Link](https://drive.google.com/open?id=1Z-atzS5Y2pOd-nEWqZRVBDMYJDreGWHH)
   - ShanghaiTech Part B: [Google Drive Link](https://drive.google.com/open?id=1zKn6YlLW3Z9ocgPbP99oz7r2nC7_TBXK)

2. **Train on Your Specific Use Case**

   - Annotate representative samples from your videos
   - Fine-tune CSRNet on your data
   - Achieve domain-specific accuracy

3. **Process Full Video with CSRNet**
   ```bash
   python process_video.py --video data.mp4 --checkpoint <path> --sample_rate 10
   ```

### For Better Coverage:

- Reduce `sample_rate` from 30 to 10 or 5 to process more frames
- Current: Processing 1 out of every 30 frames (3.3% coverage)
- Recommended: Process 1 out of every 10 frames (10% coverage)

---

## 🎯 Summary

Based on the basic computer vision analysis of `data.mp4`:

- **Estimated Total People Detected:** 722 (across 132 sampled frames)
- **Average Crowd Size:** ~5-6 people per frame
- **Crowd Type:** Sparse to moderate density
- **Video Duration:** 2 minutes 11 seconds

> ⚠️ **Important:** These are estimates from a basic algorithm. For accurate crowd counting, use CSRNet with trained weights.

---

## 📚 References

- CSRNet Paper: [https://arxiv.org/abs/1802.10062](https://arxiv.org/abs/1802.10062)
- Implementation: `model.py`, `train.py`, `test.py`
- Documentation: `README.md`, `QUICKSTART.md`

---

**Report Generated:** October 8, 2025  
**Processing Time:** ~26 seconds for 132 frames  
**Tool:** Simple Computer Vision Crowd Counter v1.0
