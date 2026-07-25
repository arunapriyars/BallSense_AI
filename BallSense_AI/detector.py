import cv2
import time
import numpy as np
from ultralytics import YOLO

class BallDetector:
    """
    CPU-Optimized Ball Detector using pretrained YOLOv8 Nano (yolov8n.pt).
    Strictly filters for class 32 ('sports ball') from the COCO dataset.
    Supports lightweight preprocessing, CLAHE lighting enhancement, and raw detection diagnostics.
    """
    SPORTS_BALL_CLASS_ID = 32

    def __init__(self, model_path="yolov8n.pt", conf_thresh=0.30, imgsz=320):
        """
        Initialize YOLOv8n detector with CPU acceleration parameters.
        :param model_path: Path or model name for Ultralytics YOLOv8.
        :param conf_thresh: Confidence threshold filter (0.20 to 0.35, default 0.30).
        :param imgsz: Inference image size (320, 416, 480, 640).
        """
        self.conf_thresh = max(0.10, min(0.90, float(conf_thresh)))
        self.imgsz = imgsz
        
        print(f"[BallSense AI] Loading {model_path} model for CPU inference...")
        self.model = YOLO(model_path)
        
        # Warmup model execution on CPU
        dummy_frame = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        _ = self.model.predict(source=dummy_frame, imgsz=self.imgsz, verbose=False, device='cpu')
        print(f"[BallSense AI] Detector ready on CPU. (imgsz={self.imgsz}, conf={self.conf_thresh:.2f})")

    def apply_clahe(self, frame, clip_limit=2.0, tile_grid_size=(8, 8)):
        """
        Step 5: Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        on the L (Lightness) channel in LAB color space to boost dim/shadowed frames.
        """
        if frame is None:
            return None
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        return enhanced

    def preprocess_frame(self, frame, alpha=1.1, beta=10, apply_clahe=True, apply_blur=False):
        """
        Preprocess frame before YOLO inference.
        Applies brightness/contrast correction and optional CLAHE / Gaussian blur.
        """
        if frame is None:
            return None
        
        processed = frame
        if apply_clahe:
            processed = self.apply_clahe(processed)
        
        # Contrast & Brightness adjustment: output = alpha * input + beta
        processed = cv2.convertScaleAbs(processed, alpha=alpha, beta=beta)
        
        if apply_blur:
            processed = cv2.GaussianBlur(processed, (3, 3), 0)

        return processed

    def benchmark_auto_resolution(self, sample_frame, target_min_fps=15.0):
        """
        Automatically determine highest resolution (320 -> 416 -> 480 -> 640)
        that maintains at least target_min_fps (15 FPS) on CPU hardware.
        """
        if sample_frame is None:
            sample_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        candidates = [320, 416, 480, 640]
        selected_imgsz = 320
        print("[BallSense AI] Benchmarking optimal inference resolution for CPU...")

        for candidate in candidates:
            latencies = []
            for _ in range(3):
                t0 = time.perf_counter()
                _ = self.model.predict(
                    source=sample_frame,
                    classes=[self.SPORTS_BALL_CLASS_ID],
                    conf=self.conf_thresh,
                    imgsz=candidate,
                    device='cpu',
                    verbose=False
                )
                latencies.append(time.perf_counter() - t0)

            avg_lat = float(np.mean(latencies))
            est_fps = 1.0 / avg_lat if avg_lat > 0 else 0.0
            print(f" -> Resolution {candidate}x{candidate}: {avg_lat*1000.0:.1f} ms (~{est_fps:.1f} FPS)")

            if est_fps >= target_min_fps:
                selected_imgsz = candidate
            else:
                break

        self.imgsz = selected_imgsz
        print(f"[BallSense AI] Selected optimal resolution: {self.imgsz}x{self.imgsz}")
        return self.imgsz

    def detect_raw(self, frame, preprocess=True, apply_clahe=False, apply_blur=False):
        """
        Step 1: Diagnostic raw detection logging before thresholding.
        Runs YOLO with minimal confidence (0.01) across all classes to log raw confidence scores.
        """
        if frame is None:
            return []

        inp_frame = self.preprocess_frame(frame, apply_clahe=apply_clahe, apply_blur=apply_blur) if preprocess else frame

        results = self.model.predict(
            source=inp_frame,
            conf=0.01, # Low threshold to capture all raw predictions
            imgsz=self.imgsz,
            device='cpu',
            verbose=False
        )

        raw_detections = []
        if len(results) > 0 and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            names = results[0].names
            for box in boxes:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = names.get(cls_id, str(cls_id))
                coords = box.xyxy[0].cpu().numpy().astype(int)
                raw_detections.append({
                    "bbox": [int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])],
                    "conf": conf,
                    "class_id": cls_id,
                    "class_name": cls_name
                })

        return raw_detections

    def detect(self, frame, preprocess=True, apply_clahe=False, apply_blur=False):
        """
        Perform sports ball detection on input frame.
        """
        if frame is None:
            return {"detected": False, "bbox": None, "conf": 0.0, "center": None, "status": "NO FRAME"}

        inp_frame = self.preprocess_frame(frame, apply_clahe=apply_clahe, apply_blur=apply_blur) if preprocess else frame

        results = self.model.predict(
            source=inp_frame,
            classes=[self.SPORTS_BALL_CLASS_ID],
            conf=self.conf_thresh,
            imgsz=self.imgsz,
            device='cpu',
            verbose=False
        )

        best_bbox = None
        best_conf = 0.0
        best_center = None

        if len(results) > 0 and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            for box in boxes:
                conf = float(box.conf[0])
                if conf > best_conf:
                    best_conf = conf
                    coords = box.xyxy[0].cpu().numpy().astype(int)
                    best_bbox = [int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])]
                    cx = int((best_bbox[0] + best_bbox[2]) / 2)
                    cy = int((best_bbox[1] + best_bbox[3]) / 2)
                    best_center = (cx, cy)

        if best_bbox is not None:
            return {
                "detected": True,
                "bbox": best_bbox,
                "conf": best_conf,
                "center": best_center,
                "status": "BALL DETECTED"
            }
        else:
            return {
                "detected": False,
                "bbox": None,
                "conf": 0.0,
                "center": None,
                "status": "NO BALL DETECTED"
            }
