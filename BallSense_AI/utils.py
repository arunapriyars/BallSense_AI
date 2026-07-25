import cv2
import threading
import time
import numpy as np

class ThreadedCamera:
    """
    Threaded camera reader to eliminate OpenCV frame buffering lag,
    maximize FPS on CPU-constrained hardware, and perform camera warm-up.
    """
    def __init__(self, source=0, width=640, height=480, warmup_frames=20):
        self.source = source
        self.warmup_frames = warmup_frames
        self.cap = cv2.VideoCapture(source)
        self.is_webcam = isinstance(source, int) or (isinstance(source, str) and source.isdigit())
        
        # Set camera resolution if using webcam
        if self.is_webcam:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, 30)

        self.grabbed, self.frame = self.cap.read()
        self.stopped = False
        self.lock = threading.Lock()
        self.thread = None

    def start(self):
        """Start background frame capture thread with auto-exposure warm-up."""
        if self.thread is None:
            self.stopped = False
            # Perform camera auto-exposure warm-up (ignore initial ~20 frames)
            if self.is_webcam and self.warmup_frames > 0:
                print(f"[BallSense AI] Warming up camera (ignoring first {self.warmup_frames} frames)...")
                for _ in range(self.warmup_frames):
                    if self.cap.isOpened():
                        self.cap.grab()
                        time.sleep(0.01)
                print("[BallSense AI] Camera warm-up complete. Auto-exposure stabilized.")

            self.thread = threading.Thread(target=self._update, daemon=True)
            self.thread.start()
        return self

    def _update(self):
        """Continuously grab the latest frame in a background loop."""
        while not self.stopped:
            if not self.cap.isOpened():
                break
            grabbed, frame = self.cap.read()
            if not grabbed:
                # End of video file or camera disconnected
                self.stopped = True
                break
            with self.lock:
                self.grabbed = grabbed
                self.frame = frame
            time.sleep(0.005) # Tiny sleep to avoid CPU thread starvation

    def read(self):
        """Return the latest captured frame."""
        with self.lock:
            if self.frame is None:
                return False, None
            return self.grabbed, self.frame.copy()

    def get_resolution(self):
        """Return (width, height) tuple of current video stream."""
        with self.lock:
            if self.frame is not None:
                h, w = self.frame.shape[:2]
                return w, h
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return w, h

    def stop(self):
        """Stop thread and release video capture."""
        self.stopped = True
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.cap.isOpened():
            self.cap.release()

    def is_opened(self):
        return self.cap.isOpened() and not self.stopped


def resize_frame(frame, max_width=640):
    """
    Resize image maintaining aspect ratio for optimized CPU processing.
    """
    if frame is None:
        return None
    h, w = frame.shape[:2]
    if w > max_width:
        ratio = max_width / float(w)
        new_h = int(h * ratio)
        return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
    return frame


def draw_styled_text(img, text, position, font_scale=0.6, color=(255, 255, 255), bg_color=(0, 0, 0), thickness=1):
    """
    Draw text with a background pill/box for legibility in computer vision overlays.
    """
    x, y = position
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size, _ = cv2.getTextSize(text, font, font_scale, thickness)
    text_w, text_h = text_size

    # Background rect
    pad = 4
    cv2.rectangle(img, (x - pad, y - text_h - pad), (x + text_w + pad, y + pad), bg_color, -1)
    # Foreground text
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
