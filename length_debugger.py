"""
Length Detection Debugger
Replicates the Swift length detection logic to analyze prediction errors.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import matplotlib.patches as patches


class LengthDetectionDebugger:
    """Replicates Swift CatchPhotoAnalyzer length detection logic."""

    def __init__(self, model_path, csv_path, images_dir):
        """
        Args:
            model_path: Path to best.pt YOLOv8 model
            csv_path: Path to delta-report.csv
            images_dir: Directory containing catch images
        """
        self.model = YOLO(model_path)
        self.csv_path = csv_path
        self.images_dir = Path(images_dir)

        # Swift constants from CatchPhotoAnalyzer.swift
        self.MIN_PRIMARY_CONFIDENCE = 0.08
        self.MIN_ASPECT = 1.0  # width / height
        self.MAX_HEIGHT_FRACTION = 0.9
        self.MAX_AREA_FRACTION = 0.8
        self.IMG_SIZE = 640.0
        self.FISH_CLASS_INDEX = 0
        self.FALLBACK_MIN_CONFIDENCE = 0.01

        # Length estimation constants (from estimateLength)
        self.PIXELS_PER_INCH = 16.6
        self.MIN_LENGTH = 10.0
        self.MAX_LENGTH = 47.0
        self.RANGE_MULTIPLIER_LOW = 0.93
        self.RANGE_MULTIPLIER_HIGH = 1.07

        self.df = pd.read_csv(csv_path)
        self.results = []

    def run_fish_detector(self, image_path):
        """
        Replicates runFishDetector from CatchPhotoAnalyzer.swift.

        Returns:
            dict with detection info or None
        """
        # Load original image to get dimensions
        img = Image.open(image_path)
        orig_w, orig_h = img.size

        # Run YOLOv8 inference
        results = self.model.predict(
            source=str(image_path),
            imgsz=640,
            conf=0.001,  # Very low to catch all detections
            verbose=False
        )

        if len(results) == 0 or len(results[0].boxes) == 0:
            return {
                'status': 'no_detections',
                'box': None,
                'confidence': 0.0,
                'reason': 'Model returned no detections'
            }

        boxes = results[0].boxes

        # CRITICAL: Ultralytics returns boxes in original image space,
        # but Swift code expects 640x640 normalized space.
        # We need to scale boxes to 640x640 space to match Swift behavior.
        scale_x = 640.0 / orig_w
        scale_y = 640.0 / orig_h

        # Find best fish box with geometry filters (primary path)
        best_box = None
        best_conf = 0.0

        # Track best raw fish box (fallback path)
        best_raw_fish_box = None
        best_raw_fish_conf = 0.0

        for box in boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # Only consider fish class (class 0)
            if cls != self.FISH_CLASS_INDEX:
                continue

            # Get box dimensions and normalize to 640x640 space (to match Swift)
            xywh_orig = box.xywh[0].cpu().numpy()
            x_center = xywh_orig[0] * scale_x
            y_center = xywh_orig[1] * scale_y
            width = xywh_orig[2] * scale_x
            height = xywh_orig[3] * scale_y

            # Track best raw fish (no filters)
            if conf > best_raw_fish_conf:
                best_raw_fish_conf = conf
                best_raw_fish_box = (box, x_center, y_center, width, height)

            # Primary path: check confidence threshold
            if conf < self.MIN_PRIMARY_CONFIDENCE:
                continue

            # Apply geometry filters (from Swift lines 444-450)
            aspect = width / max(height, 1.0)
            h_frac = height / self.IMG_SIZE
            area_frac = (width * height) / (self.IMG_SIZE * self.IMG_SIZE)

            if aspect < self.MIN_ASPECT:
                continue
            if h_frac > self.MAX_HEIGHT_FRACTION:
                continue
            if area_frac > self.MAX_AREA_FRACTION:
                continue

            # Passed all filters
            if conf > best_conf:
                best_conf = conf
                best_box = (box, x_center, y_center, width, height)

        # Return best filtered box if found
        if best_box is not None:
            box_obj, x_c, y_c, w, h = best_box
            return {
                'status': 'filtered_detection',
                'box': box_obj,
                'confidence': best_conf,
                'xywh': np.array([x_c, y_c, w, h]),
                'reason': f'Filtered detection (conf={best_conf:.3f})'
            }

        # Fallback to raw fish box if confidence >= 0.01
        if best_raw_fish_box is not None:
            if best_raw_fish_conf >= self.FALLBACK_MIN_CONFIDENCE:
                box_obj, x_c, y_c, w, h = best_raw_fish_box
                return {
                    'status': 'fallback_detection',
                    'box': box_obj,
                    'confidence': best_raw_fish_conf,
                    'xywh': np.array([x_c, y_c, w, h]),
                    'reason': f'Fallback detection (conf={best_raw_fish_conf:.3f}, failed geometry filters)'
                }
            else:
                box_obj, x_c, y_c, w, h = best_raw_fish_box
                return {
                    'status': 'too_low_confidence',
                    'box': box_obj,
                    'confidence': best_raw_fish_conf,
                    'xywh': np.array([x_c, y_c, w, h]),
                    'reason': f'Best fish too low confidence (conf={best_raw_fish_conf:.3f})'
                }

        return {
            'status': 'no_fish_class',
            'box': None,
            'confidence': 0.0,
            'reason': 'No fish class detected'
        }

    def estimate_length(self, detection_result):
        """
        Replicates estimateLength from CatchPhotoAnalyzer.swift (lines 489-517).

        Returns:
            dict with length info
        """
        if detection_result['box'] is None:
            return {
                'raw_inches': None,
                'clamped_inches': None,
                'range_low': None,
                'range_high': None,
                'display': 'Length estimate not available (photo estimate failed)',
                'averaged': None
            }

        xywh = detection_result['xywh']
        x_center, y_center, width, height = xywh

        # Use the long side of the box as proxy for fish length
        pixel_length = max(width, height)

        # Convert to inches
        raw_inches = pixel_length / self.PIXELS_PER_INCH

        # Clamp to plausible range
        clamped = np.clip(raw_inches, self.MIN_LENGTH, self.MAX_LENGTH)

        # Create ±7% range
        low = clamped * self.RANGE_MULTIPLIER_LOW
        high = clamped * self.RANGE_MULTIPLIER_HIGH

        # Format display string
        display = f"{low:.0f}–{high:.0f} inches (photo estimate)"

        # Average the range (this is what CatchChatViewModel does)
        averaged = (low + high) / 2.0

        return {
            'raw_inches': raw_inches,
            'clamped_inches': clamped,
            'range_low': low,
            'range_high': high,
            'display': display,
            'averaged': round(averaged),
            'pixel_length': pixel_length,
            'box_width': width,
            'box_height': height
        }

    def analyze_image(self, image_filename, ground_truth_length):
        """Analyze a single image and compare to ground truth."""
        image_path = self.images_dir / image_filename

        if not image_path.exists():
            return {
                'filename': image_filename,
                'status': 'image_not_found',
                'error': f'Image not found at {image_path}'
            }

        # Run detection
        detection = self.run_fish_detector(image_path)

        # Estimate length
        length_result = self.estimate_length(detection)

        # Compare to ground truth
        predicted_length = length_result['averaged']

        error = None
        error_pct = None
        if predicted_length is not None and ground_truth_length is not None:
            error = predicted_length - ground_truth_length
            error_pct = (error / ground_truth_length) * 100

        return {
            'filename': image_filename,
            'image_path': str(image_path),
            'detection_status': detection['status'],
            'detection_reason': detection['reason'],
            'confidence': detection['confidence'],
            'predicted_length': predicted_length,
            'ground_truth_length': ground_truth_length,
            'error_inches': error,
            'error_percent': error_pct,
            'length_display': length_result['display'],
            'raw_inches': length_result['raw_inches'],
            'clamped_inches': length_result['clamped_inches'],
            'pixel_length': length_result.get('pixel_length'),
            'box_width': length_result.get('box_width'),
            'box_height': length_result.get('box_height'),
            'detection': detection
        }

    def analyze_all(self):
        """Analyze all images in the CSV."""
        print(f"Analyzing {len(self.df)} images...\n")

        for idx, row in self.df.iterrows():
            filename = row['Image Filename']

            # Parse ground truth length
            final_length = row['Final Length']
            if pd.isna(final_length) or final_length == '':
                gt_length = None
            else:
                try:
                    gt_length = float(final_length)
                except:
                    gt_length = None

            # Analyze
            result = self.analyze_image(filename, gt_length)
            result['row_index'] = idx
            result['date'] = row['Date']

            self.results.append(result)

            # Print progress
            status_icon = "✓" if result['predicted_length'] is not None else "✗"
            print(f"{status_icon} {filename}: {result['detection_reason']}")
            if result['predicted_length'] is not None:
                print(f"   Predicted: {result['predicted_length']:.0f}\" | Ground Truth: {gt_length}\" | Error: {result['error_inches']:+.1f}\" ({result['error_percent']:+.1f}%)")

        return pd.DataFrame(self.results)

    def visualize_detection(self, filename, save_path=None, show=True):
        """Visualize the detection on an image."""
        # Find result for this filename
        result = next((r for r in self.results if r['filename'] == filename), None)
        if result is None:
            print(f"No result found for {filename}")
            return

        image_path = self.images_dir / filename
        img = Image.open(image_path)

        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.imshow(img)
        ax.axis('off')

        # Draw bounding box if detected
        detection = result['detection']
        if detection['box'] is not None:
            box = detection['box']
            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = xyxy

            # Scale from 640x640 back to original image size
            img_w, img_h = img.size
            scale_x = img_w / 640
            scale_y = img_h / 640

            x1 *= scale_x
            x2 *= scale_x
            y1 *= scale_y
            y2 *= scale_y

            width = x2 - x1
            height = y2 - y1

            # Draw rectangle
            color = 'green' if detection['status'] == 'filtered_detection' else 'orange'
            rect = patches.Rectangle(
                (x1, y1), width, height,
                linewidth=3, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)

            # Add label
            label = f"Conf: {detection['confidence']:.2f}\n"
            label += f"Predicted: {result['predicted_length']:.0f}\"\n"
            label += f"Actual: {result['ground_truth_length']:.0f}\"\n"
            label += f"Error: {result['error_inches']:+.1f}\" ({result['error_percent']:+.1f}%)"

            ax.text(
                x1, y1 - 10, label,
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.8),
                fontsize=10, color='white', weight='bold',
                verticalalignment='bottom'
            )

        # Add title
        title = f"{filename}\n{detection['reason']}"
        ax.set_title(title, fontsize=12, weight='bold')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def generate_report(self, output_dir=None):
        """Generate analysis report with statistics and visualizations."""
        if not self.results:
            print("No results to report. Run analyze_all() first.")
            return

        df_results = pd.DataFrame(self.results)

        print("\n" + "="*80)
        print("LENGTH DETECTION ANALYSIS REPORT")
        print("="*80)

        # Overall statistics
        total = len(df_results)
        detected = len(df_results[df_results['predicted_length'].notna()])
        detection_rate = (detected / total) * 100

        print(f"\nOVERALL STATISTICS:")
        print(f"  Total images: {total}")
        print(f"  Detections: {detected} ({detection_rate:.1f}%)")
        print(f"  Failed: {total - detected} ({100 - detection_rate:.1f}%)")

        # Breakdown by detection status
        print(f"\nDETECTION STATUS BREAKDOWN:")
        status_counts = df_results['detection_status'].value_counts()
        for status, count in status_counts.items():
            pct = (count / total) * 100
            print(f"  {status}: {count} ({pct:.1f}%)")

        # Error statistics (for detected images with ground truth)
        valid_errors = df_results[df_results['error_inches'].notna()]

        if len(valid_errors) > 0:
            print(f"\nERROR STATISTICS (n={len(valid_errors)}):")
            print(f"  Mean error: {valid_errors['error_inches'].mean():+.2f} inches ({valid_errors['error_percent'].mean():+.2f}%)")
            print(f"  Median error: {valid_errors['error_inches'].median():+.2f} inches ({valid_errors['error_percent'].median():+.2f}%)")
            print(f"  Std dev: {valid_errors['error_inches'].std():.2f} inches")
            print(f"  MAE: {valid_errors['error_inches'].abs().mean():.2f} inches")
            print(f"  Max overestimate: {valid_errors['error_inches'].max():+.2f} inches")
            print(f"  Max underestimate: {valid_errors['error_inches'].min():+.2f} inches")

            # Distribution of errors
            print(f"\nERROR DISTRIBUTION:")
            underestimate = len(valid_errors[valid_errors['error_inches'] < -2])
            close = len(valid_errors[valid_errors['error_inches'].abs() <= 2])
            overestimate = len(valid_errors[valid_errors['error_inches'] > 2])
            print(f"  Underestimate >2\": {underestimate} ({underestimate/len(valid_errors)*100:.1f}%)")
            print(f"  Within ±2\": {close} ({close/len(valid_errors)*100:.1f}%)")
            print(f"  Overestimate >2\": {overestimate} ({overestimate/len(valid_errors)*100:.1f}%)")

        # Confidence statistics
        detected_df = df_results[df_results['confidence'] > 0]
        if len(detected_df) > 0:
            print(f"\nCONFIDENCE STATISTICS:")
            print(f"  Mean: {detected_df['confidence'].mean():.3f}")
            print(f"  Median: {detected_df['confidence'].median():.3f}")
            print(f"  Min: {detected_df['confidence'].min():.3f}")
            print(f"  Max: {detected_df['confidence'].max():.3f}")

        print("\n" + "="*80)

        # Save detailed CSV
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True, parents=True)

            csv_path = output_dir / "detailed_analysis.csv"
            df_results.to_csv(csv_path, index=False)
            print(f"\nDetailed results saved to: {csv_path}")

            # Create error distribution plot
            if len(valid_errors) > 0:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

                # Error histogram
                ax1.hist(valid_errors['error_inches'], bins=20, edgecolor='black', alpha=0.7)
                ax1.axvline(0, color='red', linestyle='--', linewidth=2, label='Perfect prediction')
                ax1.set_xlabel('Error (inches)', fontsize=12)
                ax1.set_ylabel('Count', fontsize=12)
                ax1.set_title('Distribution of Length Prediction Errors', fontsize=14, weight='bold')
                ax1.legend()
                ax1.grid(alpha=0.3)

                # Scatter plot: predicted vs actual
                ax2.scatter(
                    valid_errors['ground_truth_length'],
                    valid_errors['predicted_length'],
                    alpha=0.6, s=100
                )

                # Perfect prediction line
                min_len = min(valid_errors['ground_truth_length'].min(), valid_errors['predicted_length'].min())
                max_len = max(valid_errors['ground_truth_length'].max(), valid_errors['predicted_length'].max())
                ax2.plot([min_len, max_len], [min_len, max_len], 'r--', linewidth=2, label='Perfect prediction')

                ax2.set_xlabel('Ground Truth Length (inches)', fontsize=12)
                ax2.set_ylabel('Predicted Length (inches)', fontsize=12)
                ax2.set_title('Predicted vs Actual Length', fontsize=14, weight='bold')
                ax2.legend()
                ax2.grid(alpha=0.3)

                plt.tight_layout()
                plot_path = output_dir / "error_analysis.png"
                plt.savefig(plot_path, dpi=150, bbox_inches='tight')
                print(f"Error analysis plot saved to: {plot_path}")
                plt.close()

        return df_results


def main():
    # Paths
    MODEL_PATH = "/Users/geoffsipperly/dev/EpicWatersML/runs/fish_det/steelhead_fish_v3/weights/best.pt"
    CSV_PATH = "/Users/geoffsipperly/Downloads/delta-report-2026-01-29/delta-report.csv"
    IMAGES_DIR = "/Users/geoffsipperly/Downloads/delta-report-2026-01-29/images"
    OUTPUT_DIR = "/Users/geoffsipperly/Downloads/delta-report-2026-01-29/analysis"

    # Create debugger
    debugger = LengthDetectionDebugger(MODEL_PATH, CSV_PATH, IMAGES_DIR)

    # Analyze all images
    results_df = debugger.analyze_all()

    # Generate report
    debugger.generate_report(output_dir=OUTPUT_DIR)

    # Visualize a few examples
    print("\nGenerating visualizations for sample images...")
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True, parents=True)

    # Visualize first 5 images that had detections
    detected_results = [r for r in debugger.results if r['predicted_length'] is not None][:5]
    for result in detected_results:
        save_path = output_dir / f"viz_{result['filename']}"
        debugger.visualize_detection(result['filename'], save_path=save_path, show=False)

    # Visualize first 3 failed detections
    failed_results = [r for r in debugger.results if r['predicted_length'] is None][:3]
    for result in failed_results:
        save_path = output_dir / f"viz_{result['filename']}"
        debugger.visualize_detection(result['filename'], save_path=save_path, show=False)

    print(f"\nVisualizations saved to: {output_dir}")
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
