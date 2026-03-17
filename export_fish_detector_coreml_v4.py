"""
Export Fish Detector to CoreML for iOS deployment

Usage:
  python export_fish_detector_coreml_v4.py                  # Uses v4 (after training)
  python export_fish_detector_coreml_v4.py v3               # Uses v3 (current)
  python export_fish_detector_coreml_v4.py /path/to/best.pt # Custom path
"""

import sys
import os
from pathlib import Path
from ultralytics import YOLO


def find_latest_model():
    """Find the most recently trained model."""
    base_dir = Path("/Users/geoffsipperly/dev/EpicWatersML/runs/fish_det")

    models = list(base_dir.glob("*/weights/best.pt"))
    if not models:
        return None

    # Sort by modification time, most recent first
    models.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return models[0]


def export_to_coreml(model_path=None, output_name="best"):
    """
    Export the trained YOLOv8 model to CoreML format for iOS.

    Args:
        model_path: Path to the .pt model file (or version name like "v3", "v4")
        output_name: Name for the output .mlpackage (default: "best")
    """
    # Handle different input types
    if model_path is None:
        # Try v4 first, fall back to latest
        v4_path = "/Users/geoffsipperly/dev/EpicWatersML/runs/fish_det/steelhead_fish_v4/weights/best.pt"
        if os.path.exists(v4_path):
            model_path = v4_path
        else:
            print("⚠️  v4 model not found. Looking for most recent model...")
            model_path = find_latest_model()
            if model_path is None:
                print("❌ No trained models found!")
                print("   Train a model first: python train_fish_detector_v4.py")
                return
    elif model_path in ["v3", "v4", "v42"]:
        # Handle version shortcuts
        version_map = {
            "v3": "steelhead_fish_v3",
            "v4": "steelhead_fish_v4",
            "v42": "steelhead_fish_v42"
        }
        version_dir = version_map.get(model_path, f"steelhead_fish_{model_path}")
        model_path = f"/Users/geoffsipperly/dev/EpicWatersML/runs/fish_det/{version_dir}/weights/best.pt"

    # Convert to Path object
    model_path = Path(model_path)

    # Check if model exists
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print("\nAvailable models:")
        base_dir = Path("/Users/geoffsipperly/dev/EpicWatersML/runs/fish_det")
        for model in base_dir.glob("*/weights/best.pt"):
            rel_path = model.relative_to(base_dir)
            print(f"   - {rel_path.parent.parent.name}")
        return

    # Determine output directory and name
    output_dir = Path("/Users/geoffsipperly/dev/EpicWatersML")
    output_path = output_dir / f"{output_name}.mlpackage"

    print("="*80)
    print("EXPORTING FISH DETECTOR TO COREML")
    print("="*80)
    print(f"Input model:  {model_path}")
    print(f"Output:       {output_path}")
    print(f"For Xcode:    {output_name}.mlpackage")
    print("="*80)

    # Load the trained model
    print("\nLoading model...")
    model = YOLO(str(model_path))

    # Export to CoreML
    print("Exporting to CoreML format...")
    print("(This may take a few minutes...)")

    try:
        export_path = model.export(
            format='coreml',
            imgsz=640,
            nms=False,          # Don't include NMS - Swift code handles it
            half=False,         # Use full precision (not half)
            int8=False,         # Don't quantize to int8
        )

        # Move to desired location with desired name
        export_path = Path(export_path)
        if export_path.exists():
            # Remove old output if exists
            if output_path.exists():
                import shutil
                shutil.rmtree(output_path)

            # Move to final location
            import shutil
            shutil.move(str(export_path), str(output_path))

            print("\n" + "="*80)
            print("✅ EXPORT COMPLETE!")
            print("="*80)
            print(f"CoreML model: {output_path}")
            print(f"File size:    {output_path.stat().st_size / (1024*1024):.2f} MB")

            print("\n📱 Next steps for iOS deployment:")
            print("1. Open your Xcode project")
            print("2. Locate the old 'best.mlpackage' or 'best.mlmodelc'")
            print("3. Delete it from Xcode (right-click → Delete)")
            print(f"4. Drag {output_path.name} into your Xcode project")
            print("5. Clean build folder (Cmd+Shift+K)")
            print("6. Rebuild and test on device")

            print("\n⚠️  Important:")
            print("   - Make sure the model is in your app target")
            print("   - Update the model name in Swift code if needed")
            print("   - The class names are: ['fish', 'person']")
            print("="*80)
        else:
            print(f"❌ Export failed - output not found at {export_path}")

    except Exception as e:
        print(f"\n❌ Export failed with error:")
        print(f"   {str(e)}")
        print("\nTroubleshooting:")
        print("   - Make sure coremltools is installed")
        print("   - Check that the model was trained successfully")
        print("   - Try with a different model version")


if __name__ == "__main__":
    # Parse command line arguments
    if len(sys.argv) > 1:
        model_input = sys.argv[1]
        export_to_coreml(model_path=model_input)
    else:
        export_to_coreml()
