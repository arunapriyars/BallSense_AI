import os
import re
import csv
import sys
import numpy as np

def analyze_raw_log(log_path="logs/raw_detections.log"):
    """
    Parse raw_detections.log file and generate diagnostic confidence distribution report.
    """
    if not os.path.exists(log_path):
        print(f"[Error] Log file not found: {log_path}")
        return None

    raw_confs = []
    sports_ball_confs = []
    zero_drops = 0
    total_frames = 0

    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            total_frames += 1
            if "RAW_DETECTIONS: 0" in line:
                zero_drops += 1
            else:
                # Find all confidence values in line
                confs = [float(c) for c in re.findall(r"Conf:([0-9\.]+)", line)]
                if confs:
                    raw_confs.extend(confs)
                    # Check if sports ball specifically
                    if "sports ball" in line:
                        sb_confs = [float(c) for c in re.findall(r"Cls:sports ball\(\d+\) Conf:([0-9\.]+)", line)]
                        if sb_confs:
                            sports_ball_confs.extend(sb_confs)

    print("==========================================================")
    print("      BallSense AI - Raw Diagnostic Confidence Analysis   ")
    print("==========================================================")
    print(f" Analyzed File               : {log_path}")
    print(f" Total Logged Frames         : {total_frames}")
    print(f" Zero Detections Count       : {zero_drops} ({zero_drops/max(1, total_frames)*100:.1f}%)")
    print(f" Total Detections Extracted  : {len(raw_confs)}")

    eval_confs = sports_ball_confs if sports_ball_confs else raw_confs

    if eval_confs:
        arr = np.array(eval_confs)
        print("----------------------------------------------------------")
        print(f" Confidence Score Statistics (Pre-Threshold Raw YOLO):")
        print(f"  -> Mean Confidence       : {np.mean(arr):.4f}")
        print(f"  -> Median Confidence     : {np.median(arr):.4f}")
        print(f"  -> Std Deviation         : {np.std(arr):.4f}")
        print(f"  -> Min Confidence        : {np.min(arr):.4f}")
        print(f"  -> Max Confidence        : {np.max(arr):.4f}")
        print("----------------------------------------------------------")
        print(" Confidence Distribution Histogram:")
        b_0 = np.sum(arr == 0.0) + zero_drops
        b_15 = np.sum((arr > 0.0) & (arr < 0.15))
        b_30 = np.sum((arr >= 0.15) & (arr < 0.30))
        b_50 = np.sum((arr >= 0.30) & (arr < 0.50))
        b_100 = np.sum(arr >= 0.50)

        tot = max(1, total_frames)
        print(f"  [0.00 Drop-out]  : {b_0:4d} frames ({b_0/tot*100:5.1f}%)")
        print(f"  (0.01 - 0.15)    : {b_15:4d} frames ({b_15/tot*100:5.1f}%)  <- Saved by Hysteresis Drop Thresh (0.15)")
        print(f"  [0.15 - 0.30)    : {b_30:4d} frames ({b_30/tot*100:5.1f}%)  <- Held active in Locked State")
        print(f"  [0.30 - 0.50)    : {b_50:4d} frames ({b_50/tot*100:5.1f}%)  <- Valid Detection Start Target")
        print(f"  [0.50 - 1.00]    : {b_100:4d} frames ({b_100/tot*100:5.1f}%) <- High Confidence Lock")
        print("==========================================================")
    else:
        print("No valid confidence scores parsed from raw log.")

    return eval_confs

def analyze_session_csv(csv_path):
    """Parse session CSV file for before/after comparison."""
    if not os.path.exists(csv_path):
        return
    curr_confs = []
    smooth_confs = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                curr_confs.append(float(row["Confidence"]))
                smooth_confs.append(float(row["Smoothed_Confidence"]))
            except Exception:
                pass

    if curr_confs:
        curr_arr = np.array(curr_confs)
        smooth_arr = np.array(smooth_confs)
        print("\n==========================================================")
        print("      Session Log Comparison: Raw vs Hysteresis Smoothed  ")
        print("==========================================================")
        print(f" Raw Confidence        : Mean={np.mean(curr_arr):.2f}, Std={np.std(curr_arr):.2f}, Min={np.min(curr_arr):.2f}")
        print(f" Hysteresis Smoothed   : Mean={np.mean(smooth_arr):.2f}, Std={np.std(smooth_arr):.2f}, Min={np.min(smooth_arr):.2f}")
        print(f" Jitter Reduction      : {max(0, (np.std(curr_arr) - np.std(smooth_arr)) / max(0.001, np.std(curr_arr)) * 100):.1f}% Variance Reduction")
        print("==========================================================\n")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "logs/raw_detections.log"
    analyze_raw_log(path)
    # Search for latest session csv
    log_dir = "logs"
    if os.path.exists(log_dir):
        csv_files = [os.path.join(log_dir, f) for f in os.listdir(log_dir) if f.startswith("ballsense_session_") and f.endswith(".csv")]
        if csv_files:
            latest_csv = max(csv_files, key=os.path.getmtime)
            analyze_session_csv(latest_csv)
