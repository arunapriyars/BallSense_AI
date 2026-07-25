import streamlit as st
import cv2
import numpy as np
import tempfile
import time
from PIL import Image

from detector import BallDetector
from tracker import BallTracker
from performance import PerformanceMonitor
from ui import HUDOverlay
from utils import resize_frame

# Page Configuration
st.set_page_config(
    page_title="BallSense AI - Real-Time Ball Detection Dashboard",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling for Hackathon presentation
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #00E5FF;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #B0BEC5;
        margin-bottom: 1.2rem;
    }
    .stMetric label {
        color: #B0BEC5 !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_detector(conf_thresh, imgsz):
    """Cached detector instance loader."""
    return BallDetector(model_path="yolov8n.pt", conf_thresh=conf_thresh, imgsz=imgsz)

def main():
    st.markdown('<div class="main-header">⚽ BallSense AI - Real-Time Ball Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">CPU-Optimized Real-Time Detection, Adaptive Tracking & Telemetry Dashboard for Low-Power Hardware</div>', unsafe_allow_html=True)

    st.sidebar.header("⚙️ System Configuration")
    input_type = st.sidebar.radio("Select Input Stream", ["Webcam", "Upload Video File"], index=0)
    
    st.sidebar.subheader("🎯 Detection & Hysteresis Thresholds")
    conf_thresh = st.sidebar.select_slider(
        "Confidence Start Threshold",
        options=[0.20, 0.25, 0.30, 0.35],
        value=0.30,
        help="Required confidence score to lock onto detection. Drop threshold is 0.15."
    )

    st.sidebar.subheader("⚡ Preprocessing & Lighting Filters")
    enable_clahe = st.sidebar.checkbox("CLAHE Adaptive Histogram Equalization (Dark Frames)", value=True)
    enable_preprocess = st.sidebar.checkbox("Contrast & Brightness Correction", value=True)
    enable_blur = st.sidebar.checkbox("3x3 Gaussian Blur (Webcam Noise Filter)", value=False)
    
    st.sidebar.subheader("🚀 CPU Performance & Adaptive Scheduling")
    imgsz = st.sidebar.select_slider(
        "Inference Resolution (imgsz)",
        options=[320, 416, 480, 640],
        value=320
    )
    enable_adaptive = st.sidebar.checkbox("Adaptive Scheduling (1-frame / 5-frame)", value=True)
    enable_raw_log = st.sidebar.checkbox("Enable Raw Diagnostic Logging", value=False)
    enable_hud = st.sidebar.checkbox("Render Telemetry HUD Overlay", value=True)

    st.sidebar.markdown("---")
    st.sidebar.info("""
    **Hackathon Evaluation Highlights:**
    - **Model**: YOLOv8 Nano (`yolov8n.pt`)
    - **Hysteresis**: Start >= 0.30, Drop < 0.15 (3 frames)
    - **Tracker**: CSRT/KCF/MOSSE + IoU Re-validation
    - **Lighting**: CLAHE LAB Lightness Enhancement
    - **Target**: >= 15 FPS on Intel i3 CPU
    """)

    # Telemetry Row 1
    r1_1, r1_2, r1_3, r1_4, r1_5 = st.columns(5)
    m_fps = r1_1.empty()
    m_lat = r1_2.empty()
    m_conf = r1_3.empty()
    m_dir = r1_4.empty()
    m_status = r1_5.empty()

    # Telemetry Row 2
    r2_1, r2_2, r2_3, r2_4, r2_5 = st.columns(5)
    m_stab = r2_1.empty()
    m_track = r2_2.empty()
    m_speed = r2_3.empty()
    m_cpu = r2_4.empty()
    m_ram = r2_5.empty()

    st.markdown("---")

    video_placeholder = st.empty()
    report_placeholder = st.empty()

    detector = load_detector(conf_thresh, imgsz)
    detector.conf_thresh = conf_thresh
    detector.imgsz = imgsz
    
    tracker = BallTracker(start_thresh=conf_thresh, stop_thresh=0.15)
    perf = PerformanceMonitor()

    stop_button = st.sidebar.button("⏹️ Stop Stream & View Exit Report")

    frame_counter = 0
    adaptive_stride = 1
    detection_result = {"detected": False, "bbox": None, "conf": 0.0, "center": None, "status": "NO BALL"}

    if input_type == "Webcam":
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not cap.isOpened():
            st.error("⚠️ Unable to access webcam. Verify camera permissions or switch to Video Upload.")
            return

        while cap.isOpened() and not stop_button:
            ret, raw_frame = cap.read()
            if not ret or raw_frame is None:
                break

            frame_counter += 1
            frame = resize_frame(raw_frame, max_width=640)
            res_info = f"640x480 ({detector.imgsz}p)"

            if enable_raw_log:
                raw_dets = detector.detect_raw(frame, apply_clahe=enable_clahe, apply_blur=enable_blur)
                perf.log_raw_detections(frame_counter, raw_dets)

            should_run_yolo = (frame_counter % adaptive_stride == 0) or (not enable_adaptive) or tracker.drift_detected

            if should_run_yolo:
                t_start = perf.start_inference()
                detection_result = detector.detect(
                    frame,
                    preprocess=enable_preprocess,
                    apply_clahe=enable_clahe,
                    apply_blur=enable_blur
                )
                perf.end_inference(t_start)

            tracking_state = tracker.update(detection_result, frame=frame, is_yolo_frame=should_run_yolo)

            if tracking_state["is_tracking"] and tracking_state["is_locked"] and not tracking_state["is_predicted"]:
                adaptive_stride = 5 if enable_adaptive else 1
            else:
                adaptive_stride = 1

            perf.update_frame(detection=detection_result, tracking=tracking_state)
            perf_summary = perf.get_summary()

            if enable_hud:
                output_frame = HUDOverlay.draw_hud(
                    frame, detection_result, tracking_state, perf_summary, resolution_info=res_info
                )
            else:
                output_frame = frame

            m_fps.metric("Current / Avg FPS", f"{perf_summary['fps']:.1f} / {perf_summary['avg_fps']:.1f}")
            m_lat.metric("Latency", f"{perf_summary['latency_ms']:.1f} ms")
            m_conf.metric("Conf (Curr/Smooth)", f"{tracking_state['current_conf']:.2f} / {tracking_state['smoothed_conf']:.2f}")
            m_dir.metric("Direction", tracking_state['direction'])
            
            lost_sec = tracking_state['lost_elapsed_sec']
            status_lbl = "BALL LOCKED" if tracking_state['is_tracking'] else (f"LOST ({lost_sec:.1f}s)" if lost_sec > 0 else "SEARCHING")
            m_status.metric("Ball Status", status_lbl)

            m_stab.metric("Detection Stability", f"{perf_summary['detection_stability_pct']:.1f}%")
            m_track.metric("Tracking Success", f"{perf_summary['tracking_success_pct']:.1f}%")
            m_speed.metric("Ball Speed", f"{tracking_state['speed_px_sec']:.0f} px/s")
            m_cpu.metric("CPU Usage", f"{perf_summary['cpu_percent']:.0f}%")
            m_ram.metric("Memory Usage", f"{perf_summary['memory_percent']:.0f}%")

            rgb_frame = cv2.cvtColor(output_frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

        cap.release()

    elif input_type == "Upload Video File":
        uploaded_file = st.file_uploader("Upload a video containing ball motion", type=["mp4", "avi", "mov", "mkv"])
        if uploaded_file is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_file.read())
            
            cap = cv2.VideoCapture(tfile.name)
            
            while cap.isOpened() and not stop_button:
                ret, raw_frame = cap.read()
                if not ret:
                    break

                frame_counter += 1
                frame = resize_frame(raw_frame, max_width=640)
                res_info = f"Video ({detector.imgsz}p)"

                if enable_raw_log:
                    raw_dets = detector.detect_raw(frame, apply_clahe=enable_clahe, apply_blur=enable_blur)
                    perf.log_raw_detections(frame_counter, raw_dets)

                should_run_yolo = (frame_counter % adaptive_stride == 0) or (not enable_adaptive) or tracker.drift_detected

                if should_run_yolo:
                    t_start = perf.start_inference()
                    detection_result = detector.detect(
                        frame,
                        preprocess=enable_preprocess,
                        apply_clahe=enable_clahe,
                        apply_blur=enable_blur
                    )
                    perf.end_inference(t_start)

                tracking_state = tracker.update(detection_result, frame=frame, is_yolo_frame=should_run_yolo)

                if tracking_state["is_tracking"] and tracking_state["is_locked"] and not tracking_state["is_predicted"]:
                    adaptive_stride = 5 if enable_adaptive else 1
                else:
                    adaptive_stride = 1

                perf.update_frame(detection=detection_result, tracking=tracking_state)
                perf_summary = perf.get_summary()

                if enable_hud:
                    output_frame = HUDOverlay.draw_hud(
                        frame, detection_result, tracking_state, perf_summary, resolution_info=res_info
                    )
                else:
                    output_frame = frame

                m_fps.metric("Current / Avg FPS", f"{perf_summary['fps']:.1f} / {perf_summary['avg_fps']:.1f}")
                m_lat.metric("Latency", f"{perf_summary['latency_ms']:.1f} ms")
                m_conf.metric("Conf (Curr/Smooth)", f"{tracking_state['current_conf']:.2f} / {tracking_state['smoothed_conf']:.2f}")
                m_dir.metric("Direction", tracking_state['direction'])

                lost_sec = tracking_state['lost_elapsed_sec']
                status_lbl = "BALL LOCKED" if tracking_state['is_tracking'] else (f"LOST ({lost_sec:.1f}s)" if lost_sec > 0 else "SEARCHING")
                m_status.metric("Ball Status", status_lbl)

                m_stab.metric("Detection Stability", f"{perf_summary['detection_stability_pct']:.1f}%")
                m_track.metric("Tracking Success", f"{perf_summary['tracking_success_pct']:.1f}%")
                m_speed.metric("Ball Speed", f"{tracking_state['speed_px_sec']:.0f} px/s")
                m_cpu.metric("CPU Usage", f"{perf_summary['cpu_percent']:.0f}%")
                m_ram.metric("Memory Usage", f"{perf_summary['memory_percent']:.0f}%")

                rgb_frame = cv2.cvtColor(output_frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

            cap.release()

    if perf.total_frames > 0:
        report_text = perf.generate_exit_report()
        report_placeholder.code(report_text, language="text")

if __name__ == "__main__":
    main()
