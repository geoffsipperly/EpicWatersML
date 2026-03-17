"""
Retrain Fish Detector with Updated Dataset
Uses Roboflow export with 276 images (243 train, 23 val, 10 test)
"""

from ultralytics import YOLO
from pathlib import Path

def train_fish_detector():
    """
    Train YOLOv8 fish detector with the new dataset.
    """
    # Paths
    data_yaml = "/Users/geoffsipperly/dev/EpicWatersML/data/steelhead_finder_v3/data.yaml"
    output_dir = "/Users/geoffsipperly/dev/EpicWatersML/runs/fish_det/steelhead_fish_v4"

    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load YOLOv8 nano model (fastest, smallest)
    # Options: yolov8n.pt (nano), yolov8s.pt (small), yolov8m.pt (medium)
    model = YOLO('yolov8n.pt')

    print("="*80)
    print("TRAINING FISH DETECTOR v4")
    print("="*80)
    print(f"Dataset: {data_yaml}")
    print(f"Output:  {output_dir}")
    print(f"Images:  243 train, 23 val, 10 test")
    print(f"Classes: fish, person")
    print("="*80)

    # Training parameters
    results = model.train(
        data=data_yaml,
        epochs=50,              # Number of training epochs
        imgsz=640,              # Image size (640x640)
        batch=16,               # Batch size (adjust based on GPU memory)
        name='steelhead_fish_v4',
        project='/Users/geoffsipperly/dev/EpicWatersML/runs/fish_det',
        patience=10,            # Early stopping patience
        save=True,              # Save checkpoints
        save_period=10,         # Save checkpoint every N epochs
        device='mps',           # Use Apple Silicon GPU
        workers=4,              # Number of worker threads
        optimizer='AdamW',      # Optimizer
        verbose=True,           # Verbose output
        seed=42,                # Random seed for reproducibility

        # Data augmentation (moderate)
        degrees=10.0,           # Rotation (+/- degrees)
        translate=0.1,          # Translation (+/- fraction)
        scale=0.5,              # Zoom (+/- gain)
        fliplr=0.5,             # Horizontal flip probability
        mosaic=1.0,             # Mosaic augmentation
        mixup=0.0,              # Mixup augmentation
    )

    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print(f"Best model saved to: {output_dir}/weights/best.pt")
    print(f"Metrics saved to:    {output_dir}")

    # Validation on test set
    print("\nValidating on test set...")
    metrics = model.val(split='test')

    print(f"\nTest Set Performance:")
    print(f"  mAP50:     {metrics.box.map50:.3f}")
    print(f"  mAP50-95:  {metrics.box.map:.3f}")
    print(f"  Precision: {metrics.box.p[0]:.3f}")  # For all classes
    print(f"  Recall:    {metrics.box.r[0]:.3f}")

    print("\n" + "="*80)
    print("Next steps:")
    print("1. Export to CoreML:  python export_fish_detector_coreml_v4.py")
    print("2. Test in iOS app")
    print("3. Compare with previous model (v3)")
    print("="*80)

    return results


if __name__ == "__main__":
    train_fish_detector()
