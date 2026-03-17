"""
Calibrate the pixelsPerInch constant using ground truth data.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


def calculate_optimal_pixels_per_inch(csv_path):
    """
    Calculate the optimal pixelsPerInch value using ground truth data.

    Uses the formula from Swift code:
        rawInches = pixelLength / pixelsPerInch

    Rearranged:
        pixelsPerInch = pixelLength / actualInches
    """
    df = pd.read_csv(csv_path)

    # Filter to rows with both pixel_length and ground_truth_length
    valid = df[(df['pixel_length'].notna()) & (df['ground_truth_length'].notna())].copy()

    if len(valid) == 0:
        print("No valid data found!")
        return None

    # Calculate pixelsPerInch for each image
    valid['calculated_ppi'] = valid['pixel_length'] / valid['ground_truth_length']

    # Statistics
    mean_ppi = valid['calculated_ppi'].mean()
    median_ppi = valid['calculated_ppi'].median()
    std_ppi = valid['calculated_ppi'].std()

    print("="*80)
    print("PIXELS PER INCH CALIBRATION")
    print("="*80)
    print(f"\nCurrent value in Swift: 16.6")
    print(f"\nCalibrated from {len(valid)} images:")
    print(f"  Mean:   {mean_ppi:.2f} pixels/inch")
    print(f"  Median: {median_ppi:.2f} pixels/inch")
    print(f"  Std:    {std_ppi:.2f} pixels/inch")
    print(f"  Min:    {valid['calculated_ppi'].min():.2f} pixels/inch")
    print(f"  Max:    {valid['calculated_ppi'].max():.2f} pixels/inch")

    # Calculate error reduction
    print(f"\n📊 IMPACT ANALYSIS:")
    print(f"  Current constant: 16.6 ppi")
    print(f"  Recommended:      {median_ppi:.2f} ppi")
    print(f"  Adjustment:       {((median_ppi / 16.6) - 1) * 100:+.1f}%")

    # Show distribution
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.hist(valid['calculated_ppi'], bins=20, edgecolor='black', alpha=0.7)
    plt.axvline(16.6, color='red', linestyle='--', linewidth=2, label=f'Current (16.6)')
    plt.axvline(median_ppi, color='green', linestyle='--', linewidth=2, label=f'Recommended ({median_ppi:.1f})')
    plt.xlabel('Pixels Per Inch', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.title('Distribution of Calculated Pixels Per Inch', fontsize=14, weight='bold')
    plt.legend()
    plt.grid(alpha=0.3)

    # Simulate errors with new constant
    plt.subplot(1, 2, 2)

    # Current errors
    current_predictions = valid['pixel_length'] / 16.6
    current_errors = current_predictions - valid['ground_truth_length']

    # New errors with calibrated constant
    new_predictions = valid['pixel_length'] / median_ppi
    new_errors = new_predictions - valid['ground_truth_length']

    x = np.arange(len(valid))
    width = 0.35

    plt.bar(x - width/2, np.abs(current_errors), width, label=f'Current (MAE={np.abs(current_errors).mean():.1f}")', alpha=0.7, color='red')
    plt.bar(x + width/2, np.abs(new_errors), width, label=f'Calibrated (MAE={np.abs(new_errors).mean():.1f}")', alpha=0.7, color='green')

    plt.xlabel('Image Index', fontsize=12)
    plt.ylabel('Absolute Error (inches)', fontsize=12)
    plt.title('Error Comparison: Current vs Calibrated', fontsize=14, weight='bold')
    plt.legend()
    plt.grid(alpha=0.3, axis='y')

    plt.tight_layout()

    output_path = Path(csv_path).parent / "calibration_analysis.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n📈 Calibration plot saved to: {output_path}")

    # Print detailed comparison
    print(f"\n📉 ERROR REDUCTION:")
    print(f"  Current MAE:  {np.abs(current_errors).mean():.2f} inches")
    print(f"  Calibrated MAE: {np.abs(new_errors).mean():.2f} inches")
    print(f"  Improvement:  {((1 - np.abs(new_errors).mean() / np.abs(current_errors).mean()) * 100):.1f}%")

    # Show per-image comparison
    print(f"\n📋 PER-IMAGE COMPARISON (first 10):")
    print(f"{'Filename':<30} {'Actual':>8} {'Current':>8} {'Err':>6} {'Calibrated':>10} {'Err':>6}")
    print("-" * 80)

    for idx in range(min(10, len(valid))):
        row = valid.iloc[idx]
        filename = row['filename']
        actual = row['ground_truth_length']
        curr_pred = current_predictions.iloc[idx]
        curr_err = current_errors.iloc[idx]
        new_pred = new_predictions.iloc[idx]
        new_err = new_errors.iloc[idx]

        print(f"{filename:<30} {actual:>8.0f}\" {curr_pred:>8.0f}\" {curr_err:>+6.0f}\" {new_pred:>10.0f}\" {new_err:>+6.0f}\"")

    print("\n" + "="*80)
    print(f"\n✅ RECOMMENDED ACTION:")
    print(f"   Update CatchPhotoAnalyzer.swift line 499:")
    print(f"   FROM: let pixelsPerInch: CGFloat = 16.6")
    print(f"   TO:   let pixelsPerInch: CGFloat = {median_ppi:.1f}")
    print("="*80)

    return median_ppi, valid


if __name__ == "__main__":
    csv_path = "/Users/geoffsipperly/Downloads/delta-report-2026-01-29/analysis/detailed_analysis.csv"
    optimal_ppi, data = calculate_optimal_pixels_per_inch(csv_path)
