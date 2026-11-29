"""Run the preplanned ARM curve on the fixed labeled budgets (0, 0.5, 1, 2, 5, 10%).
Source-only uses no target labels. All percentages are relative to 4,792 ARM IDs.
The base module writes detailed configurations, labels and scores for each run.
Usage: python run_arm_curve.py arm --features features.parquet --output arm_full --jobs 3
"""
import run_multimodal

if __name__ == "__main__":
    run_multimodal.TARGET_BUDGETS = (24, 48, 96, 239, 479)
    run_multimodal.main()
