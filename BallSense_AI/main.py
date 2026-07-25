import argparse
import sys
import time
import cv2

from utils import ThreadedCamera, resize_frame
from detector import BallDetector
from tracker import BallTracker
from performance import PerformanceMonitor
from ui import HUDOverlay

def parse_args():
    parser = argparse.ArgumentParser(description="BallSense AI - Real-Time Ball Detector & Telemetry Engine")
    parser.add_argument("--source", type=str, default="0", help="Video source: webcam index (e.g. 0) or path to video file")
    parser.add_argument("--imgsz", type=int, default=320, help="Inference resolution: 320, 416, 480, or 640")
    parser.add_argument("--auto-res", action="store_true", help="Enable dynamic auto-downscaling resolution if FPS < 15")
    parser.add_argument("--conf", type=float, default=0.30, help="Confidence threshold (0.20, 0.25, 0.30, 0.35)")
    parser.add_argument("--raw-log", action="store_true", help="Step 1: Enable raw per-frame YOLO detection logging for diagnostics")
    parser.add_argument("--clahe", action="store_true", default=True, help="Step 5: Apply CLAHE contrast enhancement for low lighting")
    parser.add_argument("--no-clahe", action="store_false", dest="clahe", help="Disable CLAHE preprocessing")
    parser.add_argument("--blur", action="store_true", help="Apply 3x3 Gaussian blur preprocessing")
    parser.add_argument("--no-adaptive", action="store_true", help="Disable adaptive scheduling (forces YOLO every frame)")
    parser.add_argument("--save", type=str, default="", help="Optional output MP4 filepath")
    parser.add_argument("--no-hud", action="store_true", help="Disable HUD telemetry overlay")
    return parser.parse_args()

def main():
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    print("==========================================================")
    print("           BallSense AI - Real-Time Ball Detector         ")
    print("==========================================================")
    print(f"Source               : {source}")
    print(f"Confidence Threshold : {args.conf:.2f} (Start >= 0.30, Drop < 0.15 Hysteresis)")
    print(f"CLAHE Enhancement    : {'ENABLED' if args.clahe else 'DISABLED'}")
    print(f"Raw Diagnostic Log   : {'ENABLED (logs/raw_detections.log)' if args.raw_log else 'DISABLED'}")
    print(f"Dynamic Auto-Res     : {'ENABLED' if args.auto_res else 'DISABLED'}")
    print("Hardware Target      : CPU Only (Intel i3 Optimized)")
    print("==========================================================")
    print("Controls: Press 'q' or 'ESC' to exit | 'r' to reset tracker | 's' to save screenshot")

    try:
        camera = ThreadedCamera(source=source, warmup_frames=20).start()
        detector = BallDetector(model_path="yolov8n.pt", conf_thresh=args.conf, imgsz=args.imgsz)
        tracker = BallTracker(start_thresh=args.conf, stop_thresh=0.15)
        perf = PerformanceMonitor()
    except Exception as e:
        print(f"[Error] Failed initializing modules: {e}")
        sys.exit(1)

    # Resolution downscaler hierarchy (Step 3)
    res_candidates = [640, 480, 416, 320]
    low_fps_counter = 0

    writer = None
    window_name = "BallSense AI - Real-Time Ball Detector [CPU Mode]"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 540)

    frame_counter = 0
    detection_result = {"detected": False, "bbox": None, "conf": 0.0, "center": None, "status": "INITIALIZING"}
    adaptive_stride = 1

    try:
        while True:
            grabbed, frame = camera.read()
            if not grabbed or frame is None:
                if isinstance(source, str):
                    print("[Info] End of video stream.")
                    break
                else:
                    time.sleep(0.005)
                    continue

            frame_counter += 1
            frame_resized = resize_frame(frame, max_width=640)
            cam_w, cam_h = camera.get_resolution()
            res_info = f"{cam_w}x{cam_h} ({detector.imgsz}p)"

            if args.save and writer is None:
                h, w = frame_resized.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(args.save, fourcc, 25.0, (w, h))

            # Step 1: Raw Diagnostic Detection Logging if enabled
            if args.raw_log:
                raw_dets = detector.detect_raw(frame_resized, apply_clahe=args.clahe, apply_blur=args.blur)
                perf.log_raw_detections(frame_counter, raw_dets)

            # Step 2 & 4: Adaptive Scheduling + Tracker Handoff & IoU Re-validation
            should_run_yolo = (frame_counter % adaptive_stride == 0) or args.no_adaptive or tracker.drift_detected

            if should_run_yolo:
                t_start = perf.start_inference()
                detection_result = detector.detect(
                    frame_resized,
                    preprocess=True,
                    apply_clahe=args.clahe,
                    apply_blur=args.blur
                )
                perf.end_inference(t_start)

            # Step 4: Tracker update with IoU re-validation against YOLO frame
            tracking_state = tracker.update(detection_result, frame=frame_resized, is_yolo_frame=should_run_yolo)

            # Step 2: Adaptive stride toggle based on hysteresis lock state
            if tracking_state["is_tracking"] and tracking_state["is_locked"] and not tracking_state["is_predicted"]:
                adaptive_stride = 5
            else:
                adaptive_stride = 1

            perf.update_frame(detection=detection_result, tracking=tracking_state)
            perf_summary = perf.get_summary()

            # Step 3: Dynamic Adaptive Resolution Auto-Downscaler
            if args.auto_res and perf.total_frames > 20:
                current_fps = perf_summary["fps"]
                if current_fps < 15.0:
                    low_fps_counter += 1
                    if low_fps_counter >= 15:
                        # Step down to next lower resolution
                        curr_idx = res_candidates.index(detector.imgsz) if detector.imgsz in res_candidates else 0
                        if curr_idx < len(res_candidates) - 1:
                            new_imgsz = res_candidates[curr_idx + 1]
                            detector.imgsz = new_imgsz
                            low_fps_counter = 0
                            print(f"[BallSense AI] Auto-downscaling resolution to keep FPS >= 15.0: {new_imgsz}p")
                else:
                    low_fps_counter = max(0, low_fps_counter - 1)

            if not args.no_hud:
                display_frame = HUDOverlay.draw_hud(
                    frame_resized,
                    detection_result,
                    tracking_state,
                    perf_summary,
                    resolution_info=res_info
                )
            else:
                display_frame = frame_resized.copy()

            if writer is not None:
                writer.write(display_frame)

            cv2.imshow(window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in [ord('q'), 27]:
                print("[Info] Exit requested by user.")
                break
            elif key == ord('r'):
                tracker.reset_state()
                adaptive_stride = 1
                print("[Info] Reset tracker state.")
            elif key == ord('s'):
                filename = f"ballsense_snapshot_{int(time.time())}.png"
                cv2.imwrite(filename, display_frame)
                print(f"[Info] Saved snapshot: {filename}")

    finally:
        print("[Info] Stopping video stream and generating performance report...")
        camera.stop()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

        exit_report = perf.generate_exit_report()
        print("\n" + exit_report + "\n")

if __name__ == "__main__":
    main()
