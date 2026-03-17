# Next Steps - Fish Detector Retraining & Length Calibration

**Date**: 2026-01-30
**Dataset**: Steelhead Finder v3 (276 images total)

---

## 📊 What You Have

### Dataset Breakdown:
```
Total: 276 images (from Roboflow)
├─ Train: 243 images (includes your 27 tagged photos)
├─ Valid: 23 images
└─ Test:  10 images

Location: /Users/geoffsipperly/dev/EpicWatersML/data/steelhead_finder_v3/
```

### Tagged Images:
- **27 images** in the train set have length tags (`fish_30`, `fish_32`, etc.)
- ⚠️ Tags were **NOT exported** in YOLO format (Roboflow limitation)
- You'll need to export tags separately for calibration

---

## 🎯 Two Parallel Tracks

### Track 1: Retrain Fish Detector ✅ READY
**Goal**: Improve detection accuracy with more data

### Track 2: Length Calibration ⏳ NEEDS TAG EXPORT
**Goal**: Recalibrate `pixelsPerInch` with tagged images

---

## 🚀 Track 1: Retrain Detector (Do This First)

### Step 1: Train the Model

```bash
cd /Users/geoffsipperly/dev/EpicWatersML
source vitenv/bin/activate
python train_fish_detector_v4.py
```

**Expected time**: ~30-60 minutes on Apple Silicon

**What happens**:
- Trains YOLOv8 nano on 243 images
- Validates on 23 images
- Tests on 10 images
- Saves best model to `runs/fish_det/steelhead_fish_v4/weights/best.pt`

---

### Step 2: Export to CoreML

```bash
python export_fish_detector_coreml_v4.py
```

**Output**: `best_v4.mlpackage` for iOS deployment

---

### Step 3: Deploy to iOS

1. Copy `.mlpackage` to your Xcode project
2. Replace old `best.mlpackage`
3. Clean build folder (Cmd+Shift+K)
4. Rebuild and test

---

### Step 4: Compare Performance

Test the new model vs old model:
- Detection rate (should be ~same or better)
- Confidence scores (should be higher)
- False positives (should be lower)

---

## 📏 Track 2: Length Calibration with Tagged Images

### Problem: Tags Not in Export

Roboflow's YOLO export doesn't include tags. You need to:

#### Option A: Manual Tag Export from Roboflow

1. Go to your Roboflow project
2. Export in **COCO JSON** format (includes metadata)
3. Parse the JSON to extract tags

#### Option B: Create Manual Mapping File

Create a CSV mapping filenames to lengths:

```csv
filename,length_inches
catch_2026-01-28_1.jpg,30
catch_2026-01-27_2.jpg,32
...
```

#### Option C: Use Your Existing Delta Report

You already have the data!

```bash
# Use your existing CSV
/Users/geoffsipperly/Downloads/delta-report-2026-01-29/delta-report.csv
```

---

### Recommended: Use Existing Delta Report

Since you already have 27 images with ground truth in `delta-report.csv`, just use that!

**Current calibration** (from your analysis):
- `pixelsPerInch = 11.7` ✅ Already updated in Swift

**No further action needed** unless you want to:
1. Add more tagged images
2. Recalibrate with new data
3. Train a regression model

---

## 📋 Summary: What to Do Now

### Immediate (This Week):

1. ✅ **Retrain detector**: Run `train_fish_detector_v4.py`
   - Uses all 276 images
   - Better detection accuracy

2. ✅ **Export to CoreML**: Run `export_fish_detector_coreml_v4.py`

3. ✅ **Deploy to iOS**: Replace model in Xcode

4. ✅ **Test**: Verify detection works as well or better

### Short-term (Next 2 Weeks):

5. **Monitor accuracy**: Collect new catches with human corrections

6. **Grow tagged dataset**: Add `fish_XX` tags to 20-30 more images in Roboflow

7. **Re-export when you have 50+ tagged**: Then recalibrate

### Medium-term (Next Month):

8. **Consider COCO export**: Export with metadata when you have 100+ tagged

9. **Train regression model**: Direct length prediction (I can help!)

10. **A/B test**: Compare heuristic vs regression approaches

---

## 🔧 Training Commands Quick Reference

```bash
# Activate environment
cd /Users/geoffsipperly/dev/EpicWatersML
source vitenv/bin/activate

# Train detector (v4)
python train_fish_detector_v4.py

# Export to CoreML
python export_fish_detector_coreml_v4.py

# (Later) Recalibrate with new tagged data
python calibrate_pixels_per_inch.py

# (Later) Full analysis with new delta report
python length_debugger.py
```

---

## 📊 Expected Improvements

### Detection (v3 → v4):
- **Confidence**: Should increase (more training data)
- **False positives**: Should decrease (better generalization)
- **Geometry filters**: May need adjustment if detection boxes change

### Length Estimation:
- **Already calibrated**: 11.7 ppi ✅
- **Current MAE**: ~7.1 inches (after calibration)
- **Next improvement**: Wait for 50+ tagged images, then recalibrate

---

## ❓ FAQ

### Q: Will retraining affect length estimation?
**A**: Slightly. New bounding boxes may be sized differently, which could shift the optimal `pixelsPerInch` by ~0.5-1.0. After deploying v4, collect 20-30 new catches and recalibrate if needed.

### Q: Should I retrain now or wait for more tagged images?
**A**: Retrain now! The 276 images will improve **detection**. Tags only matter for **length calibration**, which you can do later.

### Q: How do I know if v4 is better than v3?
**A**: Compare these metrics:
- mAP50 (mean Average Precision at 50% IoU)
- Detection rate on your test images
- Visual inspection of bounding boxes

### Q: What if training fails?
**A**: Check:
- GPU memory (reduce batch size to 8 if needed)
- Paths in data.yaml
- Python environment is activated

### Q: Can I cancel training mid-way?
**A**: Yes (Ctrl+C). The last saved checkpoint will be kept. You can resume or restart.

---

## 📞 Next Steps Summary

**RIGHT NOW**:
```bash
source vitenv/bin/activate
python train_fish_detector_v4.py
```

Then come back here for next steps!

---

**Generated**: 2026-01-30
**Status**: Ready to train ✅
