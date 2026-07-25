import time
import cv2
import numpy as np
from collections import deque

def compute_iou(boxA, boxB):
    """
    Calculate Intersection over Union (IoU) between two bounding boxes [x1, y1, x2, y2].
    """
    if boxA is None or boxB is None:
        return 0.0
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    inter_area = inter_w * inter_h

    boxA_area = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    boxB_area = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

    union_area = float(boxA_area + boxB_area - inter_area)
    return inter_area / union_area if union_area > 0 else 0.0

def create_opencv_tracker():
    """
    Factory function to select available lightweight OpenCV tracker.
    Priority: CSRT -> KCF -> MOSSE
    """
    tracker_type = "NONE"
    tracker = None

    methods = [
        ("CSRT", ["TrackerCSRT_create", "legacy.TrackerCSRT_create"]),
        ("KCF", ["TrackerKCF_create", "legacy.TrackerKCF_create"]),
        ("MOSSE", ["TrackerMOSSE_create", "legacy.TrackerMOSSE_create"])
    ]

    for name, funcs in methods:
        for fn_path in funcs:
            try:
                obj = cv2
                for part in fn_path.split('.'):
                    obj = getattr(obj, part)
                tracker = obj()
                tracker_type = name
                break
            except Exception:
                continue
        if tracker is not None:
            break

    return tracker, tracker_type

class BallTracker:
    """
    Upgraded CPU Tracker with Hysteresis Confidence State Machine and IoU Re-validation.
    Features:
    - Step 2: Temporal Confidence EMA + Hysteresis (start > 0.30, drop < 0.15 for 3+ consecutive frames)
    - Step 4: Tracker Handoff & IoU Re-Validation (IoU >= 0.30 check against YOLO to prevent drift)
    - Exponential Position & Bounding Box Smoothing (alpha ~ 0.3)
    - Speed (px/s) & Direction Classification
    """
    def __init__(self, max_history=20, alpha_bbox=0.3, alpha_conf=0.4,
                 start_thresh=0.30, stop_thresh=0.15, low_conf_limit=3,
                 min_move_dist=3.0, fast_speed_thresh=150.0):
        
        self.max_history = max_history
        self.alpha_bbox = alpha_bbox
        self.alpha_conf = alpha_conf

        # Step 2: Hysteresis Threshold Parameters
        self.start_thresh = start_thresh
        self.stop_thresh = stop_thresh
        self.low_conf_limit = low_conf_limit
        self.low_conf_consecutive_count = 0
        self.is_locked = False

        self.conf_history = deque(maxlen=5)
        self.smoothed_conf = 0.0
        self.history = deque(maxlen=max_history)

        self.smoothed_bbox = None # [x, y, w, h]
        self.smoothed_center = None # (cx, cy)
        self.velocity = (0.0, 0.0)
        self.last_update_time = time.perf_counter()
        self.last_detection_timestamp = None

        self.missing_count = 0
        self.consecutive_success = 0
        self.is_tracking = False
        self.direction = "STATIONARY"
        self.speed_px_sec = 0.0
        self.movement_magnitude = 0.0
        self.drift_detected = False

        self.cv_tracker, self.cv_tracker_name = create_opencv_tracker()
        self.cv_tracker_initialized = False

    def update(self, detection_result, frame=None, is_yolo_frame=True):
        """
        Update tracker with detection result, applying Hysteresis and IoU Re-validation.
        """
        now = time.perf_counter()
        dt = max(0.001, now - self.last_update_time)
        self.last_update_time = now

        detected = detection_result.get("detected", False)
        raw_bbox_xyxy = detection_result.get("bbox", None) # [x1, y1, x2, y2]
        raw_conf = float(detection_result.get("conf", 0.0))

        # Step 2: Hysteresis Confidence State Machine
        self.conf_history.append(raw_conf)

        if self.smoothed_conf == 0.0:
            self.smoothed_conf = raw_conf
        else:
            self.smoothed_conf = self.alpha_conf * raw_conf + (1.0 - self.alpha_conf) * self.smoothed_conf

        # Evaluate Lock State Transitions
        if raw_conf >= self.start_thresh:
            self.is_locked = True
            self.low_conf_consecutive_count = 0
        elif raw_conf < self.stop_thresh and self.is_locked:
            self.low_conf_consecutive_count += 1
            if self.low_conf_consecutive_count >= self.low_conf_limit:
                self.is_locked = False # Drop detection only after 3 consecutive frames < 0.15

        valid_detection = detected and (self.is_locked or raw_conf >= self.start_thresh)

        if is_yolo_frame and valid_detection and raw_bbox_xyxy is not None:
            self.last_detection_timestamp = time.time()
            self.missing_count = 0
            self.consecutive_success += 1

            rx1, ry1, rx2, ry2 = raw_bbox_xyxy
            rw = max(1, rx2 - rx1)
            rh = max(1, ry2 - ry1)
            raw_xywh = [float(rx1), float(ry1), float(rw), float(rh)]
            rcx = float(rx1 + rw / 2.0)
            rcy = float(ry1 + rh / 2.0)

            # Step 4: Tracker IoU Re-validation against YOLO detection
            if self.cv_tracker_initialized and self.smoothed_bbox is not None:
                curr_box_xyxy = [
                    int(self.smoothed_bbox[0]), int(self.smoothed_bbox[1]),
                    int(self.smoothed_bbox[0] + self.smoothed_bbox[2]),
                    int(self.smoothed_bbox[1] + self.smoothed_bbox[3])
                ]
                iou = compute_iou(curr_box_xyxy, raw_bbox_xyxy)
                if iou < 0.30:
                    # Tracker drifted! Invalidate tracker and re-lock
                    self.drift_detected = True
                    self.cv_tracker_initialized = False
                else:
                    self.drift_detected = False
            else:
                self.drift_detected = False

            self.is_tracking = True

            # Position & Box Exponential Smoothing (alpha ~ 0.3)
            if self.smoothed_bbox is None:
                self.smoothed_bbox = raw_xywh
                self.smoothed_center = (rcx, rcy)
            else:
                a = self.alpha_bbox
                for i in range(4):
                    self.smoothed_bbox[i] = a * raw_xywh[i] + (1.0 - a) * self.smoothed_bbox[i]

                prev_cx, prev_cy = self.smoothed_center
                new_cx = a * rcx + (1.0 - a) * prev_cx
                new_cy = a * rcy + (1.0 - a) * prev_cy

                vx = (new_cx - prev_cx) / dt
                vy = (new_cy - prev_cy) / dt
                self.velocity = (0.6 * vx + 0.4 * self.velocity[0], 0.6 * vy + 0.4 * self.velocity[1])
                self.smoothed_center = (new_cx, new_cy)

            # Re-initialize OpenCV Tracker with verified box
            if frame is not None:
                try:
                    init_box = (int(self.smoothed_bbox[0]), int(self.smoothed_bbox[1]),
                                int(self.smoothed_bbox[2]), int(self.smoothed_bbox[3]))
                    self.cv_tracker, self.cv_tracker_name = create_opencv_tracker()
                    if self.cv_tracker is not None:
                        self.cv_tracker.init(frame, init_box)
                        self.cv_tracker_initialized = True
                except Exception:
                    self.cv_tracker_initialized = False

        else:
            # Intermediate frame or missing YOLO frame - use OpenCV tracker or prediction
            cv_success = False
            if self.cv_tracker_initialized and self.cv_tracker is not None and frame is not None:
                try:
                    ok, track_box = self.cv_tracker.update(frame)
                    if ok:
                        tx, ty, tw, th = track_box
                        tcx = tx + tw / 2.0
                        tcy = ty + th / 2.0
                        self.smoothed_bbox = [float(tx), float(ty), float(tw), float(th)]
                        self.smoothed_center = (float(tcx), float(tcy))
                        cv_success = True
                except Exception:
                    cv_success = False

            if not cv_success:
                # Linear motion prediction fallback
                if self.is_tracking and self.missing_count < self.low_conf_limit and self.smoothed_center is not None:
                    self.missing_count += 1
                    pred_cx = self.smoothed_center[0] + self.velocity[0] * dt
                    pred_cy = self.smoothed_center[1] + self.velocity[1] * dt
                    self.smoothed_center = (pred_cx, pred_cy)

                    if self.smoothed_bbox is not None:
                        w, h = self.smoothed_bbox[2], self.smoothed_bbox[3]
                        self.smoothed_bbox[0] = pred_cx - w / 2.0
                        self.smoothed_bbox[1] = pred_cy - h / 2.0
                else:
                    # Declare Ball Lost after 3-5 failures (Step 2 Hysteresis)
                    self.is_tracking = False
                    self.is_locked = False
                    self.reset_state()
                    return self.get_state(current_conf=raw_conf)

        if self.smoothed_center is not None:
            self.history.append((int(self.smoothed_center[0]), int(self.smoothed_center[1])))

        self._analyze_movement(dt)
        return self.get_state(current_conf=raw_conf)

    def _analyze_movement(self, dt):
        if len(self.history) < 2:
            self.direction = "STATIONARY"
            self.speed_px_sec = 0.0
            self.movement_magnitude = 0.0
            return

        pts = list(self.history)
        p_old = pts[max(0, len(pts) - 4)]
        p_new = pts[-1]

        dx = p_new[0] - p_old[0]
        dy = p_new[1] - p_old[1]
        self.movement_magnitude = float(np.hypot(dx, dy))

        vx, vy = self.velocity
        self.speed_px_sec = float(np.hypot(vx, vy))

        if self.movement_magnitude < 3.0 or self.speed_px_sec < 15.0:
            self.direction = "STATIONARY"
        else:
            is_fast = self.speed_px_sec >= 150.0
            speed_tag = " (Fast)" if is_fast else " (Slow)"

            if abs(dx) > abs(dy):
                base_dir = "RIGHT" if dx > 0 else "LEFT"
                self.direction = f"{base_dir}{speed_tag}"
            else:
                self.direction = "DOWN" if dy > 0 else "UP"

    def predict_next_position(self, dt_future=0.05):
        if self.smoothed_center is None:
            return None
        cx, cy = self.smoothed_center
        vx, vy = self.velocity
        return (int(cx + vx * dt_future), int(cy + vy * dt_future))

    def reset_state(self):
        self.history.clear()
        self.conf_history.clear()
        self.smoothed_center = None
        self.smoothed_bbox = None
        self.velocity = (0.0, 0.0)
        self.direction = "STATIONARY"
        self.speed_px_sec = 0.0
        self.movement_magnitude = 0.0
        self.cv_tracker_initialized = False
        self.low_conf_consecutive_count = 0

    def get_state(self, current_conf=0.0):
        if self.smoothed_bbox:
            sx, sy, sw, sh = self.smoothed_bbox
            int_bbox = [int(sx), int(sy), int(sx + sw), int(sy + sh)]
        else:
            int_bbox = None

        int_center = (int(self.smoothed_center[0]), int(self.smoothed_center[1])) if self.smoothed_center else None

        lost_elapsed = 0.0
        if self.last_detection_timestamp is not None and not self.is_tracking:
            lost_elapsed = time.time() - self.last_detection_timestamp

        return {
            "is_tracking": self.is_tracking and self.is_locked,
            "is_locked": self.is_locked,
            "bbox": int_bbox,
            "center": int_center,
            "predicted_next": self.predict_next_position(),
            "direction": self.direction,
            "speed_px_sec": round(self.speed_px_sec, 1),
            "movement_magnitude": round(self.movement_magnitude, 1),
            "trajectory": list(self.history),
            "current_conf": round(current_conf, 2),
            "smoothed_conf": round(self.smoothed_conf, 2),
            "is_predicted": self.missing_count > 0,
            "drift_detected": self.drift_detected,
            "missing_count": self.missing_count,
            "lost_elapsed_sec": round(lost_elapsed, 1),
            "tracker_engine": self.cv_tracker_name
        }
