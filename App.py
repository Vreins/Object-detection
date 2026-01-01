import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import streamlit as st
from streamlit_option_menu import option_menu
from ultralytics import YOLO
import subprocess
import tempfile
# ---------------------------
# CONFIG
# ---------------------------
YOLO_WEIGHTS = "best.pt"       # Replace with your model (best.pt)
IMG_SIZE = 416
CONF_THRESHOLD = 0.35
DEVICE = 'cpu'                    # 'cpu', 'cuda', or auto: 0

# ---------------------------
# Load YOLO model
# ---------------------------
@st.cache_resource(show_spinner=False)
def load_yolo(weights_path):
    model = YOLO(weights_path)
    model.to(DEVICE)
    return model

try:
    model = load_yolo(YOLO_WEIGHTS)
except Exception as e:
    st.error(f"Failed to load YOLO model at {YOLO_WEIGHTS}: {e}")
    model = None

# ---------------------------
# Detection on a single frame
# ---------------------------
def annotate_frame_with_yolo(frame_bgr, model, conf=CONF_THRESHOLD):

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    results = model.predict(
        source=frame_rgb,
        imgsz=IMG_SIZE,
        conf=conf,
        verbose=False,
        device=DEVICE
    )

    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]
    r = results[0]

    # Dynamic scale for big/small footage
    scale = max(0.8, min(w, h) / 500)

    box_thickness = int(4 * scale)
    text_scale = 1.1 * scale
    text_thickness = int(3 * scale)

    boxes_list = []

    # --- Create UNIQUE COLORS FOR EVERY CLASS ---
    class_colors = {}
    for i, name in model.names.items():
        hue = int((i * 35) % 179)   # Different hue for each class
        color = cv2.cvtColor(
            np.uint8([[[hue, 255, 255]]]),
            cv2.COLOR_HSV2BGR
        )[0][0]
        class_colors[name] = (int(color[0]), int(color[1]), int(color[2]))

    if hasattr(r, "boxes") and len(r.boxes) > 0:
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        names = model.names

        for bb, c, cl in zip(xyxy, confs, clss):
            x1, y1, x2, y2 = map(int, bb)
            label = names.get(cl, str(cl))

            boxes_list.append((x1, y1, x2, y2, float(c), label))

            color = class_colors[label]  # Unique color

            # Draw THICK bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, box_thickness)

            # Text
            text = f"{label.upper()} {c:.2f}"
            (tw, th), _ = cv2.getTextSize(text,
                                          cv2.FONT_HERSHEY_SIMPLEX,
                                          text_scale,
                                          text_thickness)

            # Text background box
            cv2.rectangle(
                annotated,
                (x1, y1 - th - 12),
                (x1 + tw + 10, y1),
                color,
                -1
            )

            # Put text
            cv2.putText(
                annotated, text,
                (x1 + 5, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                text_scale,
                (255, 255, 255),
                text_thickness,
                cv2.LINE_AA
            )

    return annotated, boxes_list


# ---------------------------
# Video file processing
# ---------------------------
def process_video_with_yolov8(input_path, output_path, model):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise IOError("Cannot open video file")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLOv8 expects RGB
        results = model(frame[..., ::-1])  # BGR -> RGB
        annotated_frame = results[0].plot()  # returns BGR annotated frame

        out.write(annotated_frame)

    cap.release()
    out.release()
    return output_path
# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="YOLO Mask Detector", layout="wide", page_icon="😷")

selected = option_menu(
    menu_title=None,
    options=["Home", "Image", "Video File", "Live Webcam"],
    icons=["house-fill", "image", "file-earmark-video", "camera-video"],
    default_index=0,
    orientation="horizontal",
)

# ---------------------------
# HOME
# ---------------------------
if selected == "Home":
    st.title("💚 YOLO Face Mask Detection")
    st.write("""
    Detect **Mask** / **No Mask** using YOLOv8/YOLOv9.

    **Features:**
    - Image detection  
    - Video file processing  
    - Real-time webcam detection  
    """)

    st.info(f"Model loaded: {YOLO_WEIGHTS}")

# ---------------------------
# IMAGE DETECTION
# ---------------------------
elif selected == "Image":
    st.header("🖼 Image Detection")

    uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Input Image")

        if st.button("Detect"):
            frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            annotated, boxes = annotate_frame_with_yolo(frame, model)
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
            st.success(f"Found {len(boxes)} objects")

# ---------------------------
# VIDEO FILE DETECTION
# ---------------------------
elif selected == "Video File":
    st.header("🎞 Video Detection")

    st.title("YOLOv8 Video Detection")

    video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

    if video:
        # Save uploaded video to temp file
        temp_in = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        temp_in.write(video.read())

        st.subheader("📌 Original Video")
        st.video(temp_in.name)

        process_clicked = st.button("Process Video")

        if process_clicked:
            temp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")

            with st.spinner("Processing..."):
                saved = process_video_with_yolov8(temp_in.name, temp_out.name, model)

            st.success("Processing Complete!")

            # Display processed video BELOW the original one
            st.subheader("✅ Processed Video")
            st.video(saved)

            st.download_button(
                label="⬇️ Download Output Video",
                data=open(saved, "rb").read(),
                file_name="output.mp4",
                mime="video/mp4"
            )

# ---------------------------
# LIVE WEBCAM REAL-TIME
# ---------------------------
elif selected == "Live Webcam":
    st.header("📷 Live Webcam Detection")

    start = st.button("Start Webcam")
    stop = st.button("Stop Webcam")

    if start:
        st.session_state["run_webcam"] = True
    if stop:
        st.session_state["run_webcam"] = False

    frame_placeholder = st.empty()
    fps_placeholder = st.empty()

    if "run_webcam" not in st.session_state:
        st.session_state.run_webcam = False

    if st.session_state.run_webcam:
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Webcam not available")
            st.session_state.run_webcam = False
        else:
            prev = time.time()

            while st.session_state.run_webcam:
                ret, frame = cap.read()
                if not ret:
                    break

                annotated, _ = annotate_frame_with_yolo(frame, model)
                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(annotated_rgb, use_container_width=True)

                # FPS calculation
                now = time.time()
                fps = 1 / (now - prev)
                prev = now
                fps_placeholder.write(f"**FPS:** {fps:.1f}")

            cap.release()
            frame_placeholder.empty()
            fps_placeholder.empty()
