import os
import csv
import time
import psutil
from collections import deque
import numpy as np

class PerformanceMonitor:
    """
    Real-time performance monitor & telemetry logger for BallSense AI.
    Features:
    - Step 1: Raw diagnostic detection logger (`logs/raw_detections.log`)
    - Processed frames, FPS, latency, stability %, tracking success %
    - System resource tracking (CPU %, RAM %) via psutil
    - CSV session telemetry logging (`logs/ballsense_session_<timestamp>.csv`)
    - Exit performance summary report
    """
    def __init__(self, history_len=30, log_dir="logs"):
        self.history_len = history_len
        self.frame_times = deque(maxlen=history_len)
        self.inference_latencies = deque(maxlen=history_len)
        self.all_fps = []
        
        self.total_frames = 0
        self.detected_frames = 0
        self.tracking_frames = 0
        
        self.all_confidences = []
        self.all_speeds = []
        
        self.start_time = time.time()
        self.last_frame_time = time.perf_counter()

        self.detection_history = deque(maxlen=100)

        self.log_dir = log_dir
        self.log_file = None
        self.csv_writer = None
        self.raw_log_file = None
        self._init_logging()

    def _init_logging(self):
        """Safely initialize CSV logging and raw diagnostic logging."""
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            filename = f"ballsense_session_{int(time.time())}.csv"
            filepath = os.path.join(self.log_dir, filename)
            self.log_file = open(filepath, mode='w', newline='', encoding='utf-8')
            self.csv_writer = csv.writer(self.log_file)
            self.csv_writer.writerow([
                "Timestamp", "FPS", "Latency_ms", "Confidence", "Smoothed_Confidence",
                "Pos_X", "Pos_Y", "Movement_Direction", "Speed_px_s", "Runtime_sec"
            ])
            print(f"[BallSense AI] Logging session telemetry to: {filepath}")
        except Exception as e:
            print(f"[Warning] Failed initializing CSV logger: {e}")

    def log_raw_detections(self, frame_idx, raw_detections):
        """
        Step 1: Raw diagnostic detection logger.
        Logs every raw YOLO prediction per frame (all classes, all confidences before thresholding).
        """
        try:
            if self.raw_log_file is None:
                raw_filepath = os.path.join(self.log_dir, "raw_detections.log")
                self.raw_log_file = open(raw_filepath, mode='a', encoding='utf-8')

            now_ts = time.time()
            if not raw_detections:
                self.raw_log_file.write(f"Frame {frame_idx:05d} | TS: {now_ts:.3f} | RAW_DETECTIONS: 0 | NO_OBJECTS\n")
            else:
                det_strs = []
                for d in raw_detections:
                    det_strs.append(f"[Cls:{d['class_name']}({d['class_id']}) Conf:{d['conf']:.4f} BBox:{d['bbox']}]")
                self.raw_log_file.write(f"Frame {frame_idx:05d} | TS: {now_ts:.3f} | RAW_DETECTIONS: {len(raw_detections)} | {' '.join(det_strs)}\n")
            
            if frame_idx % 20 == 0 and self.raw_log_file:
                self.raw_log_file.flush()
        except Exception as e:
            pass

    def start_inference(self):
        return time.perf_counter()

    def end_inference(self, start_t):
        latency_ms = (time.perf_counter() - start_t) * 1000.0
        self.inference_latencies.append(latency_ms)
        return latency_ms

    def update_frame(self, detection=None, tracking=None):
        current_time = time.perf_counter()
        delta = current_time - self.last_frame_time
        if delta > 0:
            self.frame_times.append(delta)
            curr_fps = 1.0 / delta
            self.all_fps.append(curr_fps)
        self.last_frame_time = current_time
        self.total_frames += 1

        is_detected = detection.get("detected", False) if detection else False
        conf = float(detection.get("conf", 0.0)) if detection else 0.0
        is_tracking = tracking.get("is_tracking", False) if tracking else False
        smoothed_conf = float(tracking.get("smoothed_conf", conf)) if tracking else conf
        speed = float(tracking.get("speed_px_sec", 0.0)) if tracking else 0.0
        direction = tracking.get("direction", "STATIONARY") if tracking else "STATIONARY"
        center = tracking.get("center", (None, None)) if tracking else (None, None)

        if is_detected:
            self.detected_frames += 1
            if conf > 0:
                self.all_confidences.append(conf)

        if is_tracking:
            self.tracking_frames += 1
            if speed > 0:
                self.all_speeds.append(speed)

        now_ts = time.time()
        record = {
            "timestamp": now_ts,
            "confidence": conf,
            "smoothed_confidence": smoothed_conf,
            "position": center,
            "direction": direction,
            "speed": speed
        }
        self.detection_history.append(record)

        if self.csv_writer is not None:
            try:
                cx_val = center[0] if center and center[0] is not None else ""
                cy_val = center[1] if center and center[1] is not None else ""
                self.csv_writer.writerow([
                    round(now_ts, 2),
                    round(self.fps, 1),
                    round(self.avg_latency_ms, 1),
                    round(conf, 2),
                    round(smoothed_conf, 2),
                    cx_val,
                    cy_val,
                    direction,
                    round(speed, 1),
                    round(self.uptime_sec, 1)
                ])
                if self.total_frames % 25 == 0 and self.log_file is not None:
                    self.log_file.flush()
            except Exception:
                pass

    @property
    def fps(self):
        if not self.frame_times:
            return 0.0
        avg_time = np.mean(self.frame_times)
        return 1.0 / avg_time if avg_time > 0 else 0.0

    @property
    def avg_fps(self):
        if not self.all_fps:
            return 0.0
        return float(np.mean(self.all_fps))

    @property
    def max_fps(self):
        if not self.all_fps:
            return 0.0
        return float(np.max(self.all_fps))

    @property
    def avg_latency_ms(self):
        if not self.inference_latencies:
            return 0.0
        return float(np.mean(self.inference_latencies))

    @property
    def uptime_sec(self):
        return time.time() - self.start_time

    @property
    def detection_stability_pct(self):
        if self.total_frames == 0:
            return 0.0
        return (self.detected_frames / float(self.total_frames)) * 100.0

    @property
    def tracking_success_pct(self):
        if self.total_frames == 0:
            return 0.0
        return (self.tracking_frames / float(self.total_frames)) * 100.0

    @property
    def system_resources(self):
        try:
            cpu_pct = psutil.cpu_percent(interval=None)
            mem_info = psutil.virtual_memory()
            mem_pct = mem_info.percent
        except Exception:
            cpu_pct, mem_pct = 0.0, 0.0
        return cpu_pct, mem_pct

    def get_summary(self):
        cpu_pct, mem_pct = self.system_resources
        avg_conf = float(np.mean(self.all_confidences)) if self.all_confidences else 0.0
        max_conf = float(np.max(self.all_confidences)) if self.all_confidences else 0.0
        avg_speed = float(np.mean(self.all_speeds)) if self.all_speeds else 0.0

        return {
            "fps": round(self.fps, 1),
            "avg_fps": round(self.avg_fps, 1),
            "max_fps": round(self.max_fps, 1),
            "latency_ms": round(self.avg_latency_ms, 1),
            "total_frames": self.total_frames,
            "detected_frames": self.detected_frames,
            "tracking_frames": self.tracking_frames,
            "detection_stability_pct": round(self.detection_stability_pct, 1),
            "tracking_success_pct": round(self.tracking_success_pct, 1),
            "avg_confidence": round(avg_conf, 2),
            "max_confidence": round(max_conf, 2),
            "avg_ball_speed": round(avg_speed, 1),
            "cpu_percent": round(cpu_pct, 1),
            "memory_percent": round(mem_pct, 1),
            "uptime_sec": round(self.uptime_sec, 1)
        }

    def generate_exit_report(self):
        if self.log_file is not None:
            try:
                self.log_file.close()
            except Exception:
                pass

        if self.raw_log_file is not None:
            try:
                self.raw_log_file.close()
            except Exception:
                pass

        summary = self.get_summary()
        report = []
        report.append("==========================================================")
        report.append("          BallSense AI - Final Performance Report         ")
        report.append("==========================================================")
        report.append(f" Total Runtime              : {summary['uptime_sec']:.1f} seconds")
        report.append(f" Total Processed Frames     : {summary['total_frames']}")
        report.append(f" Total Successful Detections: {summary['detected_frames']}")
        report.append(f" Average FPS                : {summary['avg_fps']:.1f} FPS")
        report.append(f" Maximum FPS                : {summary['max_fps']:.1f} FPS")
        report.append(f" Average Inference Latency  : {summary['latency_ms']:.1f} ms")
        report.append(f" Detection Stability        : {summary['detection_stability_pct']:.1f}%")
        report.append(f" Tracking Success Rate      : {summary['tracking_success_pct']:.1f}%")
        report.append(f" Average Ball Confidence    : {summary['avg_confidence']*100:.1f}%")
        report.append(f" Maximum Ball Confidence    : {summary['max_confidence']*100:.1f}%")
        report.append(f" Average Ball Speed         : {summary['avg_ball_speed']:.1f} px/sec")
        report.append(f" CPU Usage (End)            : {summary['cpu_percent']:.1f}%")
        report.append(f" Memory Usage (End)         : {summary['memory_percent']:.1f}%")
        report.append("==========================================================")

        return "\n".join(report)
