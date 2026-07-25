import cv2
import numpy as np

class HUDOverlay:
    """
    Hackathon-grade telemetry HUD & visual overlay renderer for BallSense AI.
    Renders high-contrast bounding boxes, target reticles, motion trajectory trails,
    linear predicted next position markers, and telemetry metrics banner.
    """
    # Color palette (BGR format for OpenCV)
    COLOR_CYAN = (255, 255, 0)
    COLOR_NEON_GREEN = (0, 255, 127)
    COLOR_ORANGE = (0, 140, 255)
    COLOR_RED = (50, 50, 255)
    COLOR_DARK_BG = (15, 15, 20)
    COLOR_WHITE = (255, 255, 255)
    COLOR_LIGHT_GRAY = (200, 200, 200)
    COLOR_PURPLE = (255, 105, 180)

    @classmethod
    def draw_hud(cls, frame, detection, tracking, perf_summary, resolution_info="640x480 (320p)"):
        """
        Main overlay renderer method.
        :param frame: Input BGR numpy frame.
        :param detection: Detection dict from BallDetector.
        :param tracking: Tracking dict from BallTracker.
        :param perf_summary: Performance summary dict from PerformanceMonitor.
        :param resolution_info: String describing webcam & inference resolution.
        :return: Processed frame with HUD elements overlayed.
        """
        if frame is None:
            return None
        output = frame.copy()
        h, w = output.shape[:2]

        # 1. Draw top telemetry bar (FPS, Latency, Res, CPU/RAM)
        cls._draw_top_bar(output, perf_summary, resolution_info)

        # 2. Draw 20-point fading trajectory trail (Priority 7)
        trajectory = tracking.get("trajectory", [])
        if len(trajectory) > 1:
            for i in range(1, len(trajectory)):
                alpha = float(i) / len(trajectory)
                color_intensity = int(255 * alpha)
                color = (color_intensity, 255, int(255 * (1.0 - alpha)))
                thickness = max(1, int(3 * alpha))
                cv2.line(output, trajectory[i - 1], trajectory[i], color, thickness, cv2.LINE_AA)

        # 3. Draw bounding box, confidence labels, and linear predicted next position (Priority 4, 5, 8)
        bbox = tracking.get("bbox") if tracking.get("is_tracking") else detection.get("bbox")
        curr_conf = tracking.get("current_conf", detection.get("conf", 0.0))
        smooth_conf = tracking.get("smoothed_conf", curr_conf)
        pred_pos = tracking.get("predicted_next")

        if bbox is not None:
            x1, y1, x2, y2 = bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            box_color = cls.COLOR_NEON_GREEN if not tracking.get("is_predicted") else cls.COLOR_ORANGE
            
            # Main smooth bounding box
            cv2.rectangle(output, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)

            # Target Corner reticles for futuristic HUD aesthetics
            corner_len = min(15, (x2 - x1) // 3, (y2 - y1) // 3)
            if corner_len > 2:
                cv2.line(output, (x1, y1), (x1 + corner_len, y1), box_color, 3)
                cv2.line(output, (x1, y1), (x1, y1 + corner_len), box_color, 3)
                cv2.line(output, (x2, y1), (x2 - corner_len, y1), box_color, 3)
                cv2.line(output, (x2, y1), (x2, y1 + corner_len), box_color, 3)
                cv2.line(output, (x1, y2), (x1 + corner_len, y2), box_color, 3)
                cv2.line(output, (x1, y2), (x1, y2 - corner_len), box_color, 3)
                cv2.line(output, (x2, y2), (x2 - corner_len, y2), box_color, 3)
                cv2.line(output, (x2, y2), (x2, y2 - corner_len), box_color, 3)

            # Ball Center crosshair dot
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.circle(output, (cx, cy), 4, cls.COLOR_CYAN, -1)
            cv2.circle(output, (cx, cy), 8, cls.COLOR_CYAN, 1, cv2.LINE_AA)

            # Linear Predicted Next Position Dot & Line (Priority 8)
            if pred_pos is not None:
                px, py = pred_pos
                px, py = max(0, min(w, px)), max(0, min(h, py))
                cv2.line(output, (cx, cy), (px, py), cls.COLOR_PURPLE, 1, cv2.LINE_AA)
                cv2.circle(output, (px, py), 4, cls.COLOR_PURPLE, -1)
                cv2.putText(output, "Next", (px + 6, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, cls.COLOR_PURPLE, 1, cv2.LINE_AA)

            # Label Pill with Current & Smoothed Confidence (Priority 5)
            label_text = f"Ball: {curr_conf:.2f} (Smooth: {smooth_conf:.2f})"
            if tracking.get("is_predicted"):
                label_text += " [Pred]"

            (txt_w, txt_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            tag_y = max(txt_h + 6, y1 - 6)
            cv2.rectangle(output, (x1, tag_y - txt_h - 6), (x1 + txt_w + 8, tag_y + 2), box_color, -1)
            cv2.putText(output, label_text, (x1 + 4, tag_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

        # 4. Draw bottom status footer bar (Stability, Lost Elapsed, Speed, Direction)
        cls._draw_footer_bar(output, tracking, perf_summary)

        return output

    @classmethod
    def _draw_top_bar(cls, img, perf, resolution_info):
        """Draw telemetry header bar displaying FPS, Latency, Res, CPU & Memory."""
        h, w = img.shape[:2]
        bar_h = 42

        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), cls.COLOR_DARK_BG, -1)
        cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
        cv2.line(img, (0, bar_h), (w, bar_h), cls.COLOR_CYAN, 1)

        # Left Title
        cv2.putText(img, "BallSense AI", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, cls.COLOR_CYAN, 2, cv2.LINE_AA)

        fps = perf.get("fps", 0.0)
        avg_fps = perf.get("avg_fps", 0.0)
        lat = perf.get("latency_ms", 0.0)
        cpu = perf.get("cpu_percent", 0.0)
        ram = perf.get("memory_percent", 0.0)

        fps_color = cls.COLOR_NEON_GREEN if fps >= 15 else cls.COLOR_RED
        
        # Telemetry metrics text
        metrics_text = f"FPS: {fps:.1f} (Avg: {avg_fps:.1f}) | Lat: {lat:.1f}ms | Res: {resolution_info} | CPU: {cpu:.0f}% RAM: {ram:.0f}%"
        (txt_w, _), _ = cv2.getTextSize(metrics_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(img, metrics_text, (max(140, w - txt_w - 10), 26), cv2.FONT_HERSHEY_SIMPLEX, 0.42, fps_color, 1, cv2.LINE_AA)

    @classmethod
    def _draw_footer_bar(cls, img, tracking, perf):
        """Draw bottom direction, speed, stability & Ball Lost status bar."""
        h, w = img.shape[:2]
        bar_h = 36
        y_start = h - bar_h

        overlay = img.copy()
        cv2.rectangle(overlay, (0, y_start), (w, h), cls.COLOR_DARK_BG, -1)
        cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
        cv2.line(img, (0, y_start), (w, y_start), (50, 50, 60), 1)

        is_tracking = tracking.get("is_tracking", False)
        lost_elapsed = tracking.get("lost_elapsed_sec", 0.0)

        # Priority 11: Ball Lost / Ball Detected status
        if is_tracking:
            status_text = "BALL DETECTED"
            status_color = cls.COLOR_NEON_GREEN
        else:
            status_text = f"BALL LOST ({lost_elapsed:.1f}s)" if lost_elapsed > 0 else "SEARCHING BALL..."
            status_color = cls.COLOR_ORANGE if lost_elapsed < 3.0 else cls.COLOR_RED

        cv2.putText(img, status_text, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1, cv2.LINE_AA)

        # Priority 10 & 6: Detection Stability %, Speed (px/s), Direction
        stability = perf.get("detection_stability_pct", 0.0)
        direction = tracking.get("direction", "STATIONARY")
        speed = tracking.get("speed_px_sec", 0.0)

        footer_right = f"Stab: {stability:.1f}% | Speed: {speed:.0f}px/s | Dir: {direction}"
        (txt_w, _), _ = cv2.getTextSize(footer_right, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(img, footer_right, (w - txt_w - 10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, cls.COLOR_CYAN, 1, cv2.LINE_AA)
