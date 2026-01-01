import os
import cv2
import time
import base64
import numpy as np
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import tempfile

# ------------------------
# CONFIG
# ------------------------
YOLO_WEIGHTS = "best.pt"
IMG_SIZE = 416
CONF_THRESHOLD = 0.35
DEVICE = "cpu"

# ------------------------
# APP
# ------------------------
app = FastAPI(title="YOLO Mask Detection API")
app.mount("/static", StaticFiles(directory="static"), name="static")

# ------------------------
# MODEL (lazy loaded)
# ------------------------
model = None

def get_model():
    global model
    if model is None:
        print("🔥 Loading YOLO model...")
        model = YOLO(YOLO_WEIGHTS)
        model.to(DEVICE)
        print("✅ YOLO loaded")
    return model

# ------------------------
# HELPERS
# ------------------------
def image_to_base64(img: Image.Image):
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

# ------------------------
# IMAGE ANNOTATION
# ------------------------
def annotate_image(image: Image.Image):
    model = get_model()
    img_np = np.array(image)

    results = model.predict(
        img_np,
        imgsz=IMG_SIZE,
        conf=CONF_THRESHOLD,
        device=DEVICE,
        verbose=False
    )

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    try:
        font = ImageFont.truetype("arial.ttf", size=max(18, image.height // 25))
    except:
        font = ImageFont.load_default()

    detections = []

    for r in results:
        if r.boxes is None:
            continue

        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls in zip(boxes, confs, clss):
            x1, y1, x2, y2 = map(int, box)
            label = model.names[cls]

            color = (0, 200, 0) if "mask" in label.lower() else (220, 0, 0)

            draw.rectangle([x1, y1, x2, y2], outline=color, width=4)

            text = f"{label.upper()} {conf:.2f}"
            tw, th = draw.textbbox((0, 0), text, font=font)[2:]
            draw.rectangle([x1, y1-th-8, x1+tw+8, y1], fill=color)
            draw.text((x1+4, y1-th-4), text, fill="white", font=font)

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "label": label,
                "confidence": float(conf)
            })

    return annotated, detections

# ------------------------
# VIDEO PROCESSING
# ------------------------
def process_video(input_path: str, output_path: str):
    model = get_model()

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),  # works with opencv-headless
        fps,
        (w, h)
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO expects RGB; .plot() returns BGR
        results = model.predict(frame[..., ::-1], imgsz=IMG_SIZE, conf=CONF_THRESHOLD, device=DEVICE, verbose=False)
        annotated = results[0].plot()
        out.write(annotated)

    cap.release()
    out.release()

# ------------------------
# API ENDPOINTS
# ------------------------
@app.get("/warmup")
async def warmup():
    get_model()
    return {"status": "ready"}

@app.post("/detect/")
async def detect(file: UploadFile = File(...)):
    image = Image.open(file.file).convert("RGB")
    annotated, detections = annotate_image(image)

    return JSONResponse({
        "image": image_to_base64(annotated),
        "detections": detections,
        "count": len(detections)
    })

@app.post("/detect-video/")
async def detect_video(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix or ".mp4"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_in:
        temp_in.write(await file.read())
        input_path = temp_in.name

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_out:
        output_path = temp_out.name

    process_video(input_path, output_path)

    return FileResponse(
        output_path,
        media_type="video/mp4",
        filename="output.mp4"
    )

# =====================================================
# FRONTEND (HTML)
# =====================================================
@app.get("/", response_class=HTMLResponse)
async def home():
    return HTMLResponse("""
<!DOCTYPE html>
<html>
<head>
<title>YOLO Mask Detection</title>
<link rel="stylesheet"
 href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css">
</head>
<body class="p-5">

<h1 class="fw-bold">YOLO Face Mask Detection 😷</h1>
<p class="lead">
Upload images, videos, or use your camera for real-time mask detection.
</p>

<a href="/detect-page" class="btn btn-primary btn-lg">
Start Detection →
</a>

</body>
</html>
""")

@app.get("/detect-page", response_class=HTMLResponse)
async def detect_page():
    return HTMLResponse("""
<!DOCTYPE html>
<html>
<head>
<title>Detection</title>
<link rel="stylesheet"
 href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css">
</head>
<body class="p-4">

<a href="/" class="btn btn-outline-secondary mb-3">← Home</a>

<h3>Detection</h3>

<button class="btn btn-primary" onclick="showTab('image')">Image</button>
<button class="btn btn-secondary" onclick="showTab('camera')">Camera</button>
<button class="btn btn-dark" onclick="showTab('video')">Video</button>

<hr>

<!-- IMAGE UPLOAD -->
<div id="imageTab">
<input type="file" id="fileInput" accept="image/*">
<button class="btn btn-success" onclick="detectUpload()">Detect</button>
<br><br>
<div class="d-flex gap-3">
<canvas id="origCanvas" width="640" height="480"></canvas>
<canvas id="canvas" width="640" height="480"></canvas>
</div>
</div>

<!-- CAMERA -->
<div id="cameraTab" style="display:none;">
<video id="video" autoplay width="640" height="480"></video>
<canvas id="camCanvas" width="640" height="480"></canvas>
</div>

<!-- VIDEO UPLOAD -->
<div id="videoTab" style="display:none;">
<input type="file" id="videoInput" accept="video/*">
<button class="btn btn-success" onclick="detectVideo()">Process Video</button>
<br><br>
<video id="videoOriginal" controls width="480"></video>
<video id="videoOutput" controls width="480"></video>
</div>

<script>
// ------------------ TAB SWITCHING ------------------
function showTab(tab){
 ["imageTab","cameraTab","videoTab"].forEach(t =>
  document.getElementById(t).style.display="none"
 );
 document.getElementById(tab+"Tab").style.display="block";
 if(tab==="camera") startCam();
}

// ------------------ IMAGE UPLOAD ------------------
const fileInput = document.getElementById("fileInput");
const origCanvas = document.getElementById("origCanvas");
const origCtx = origCanvas.getContext("2d");

fileInput.onchange = () => {
 const img = new Image();
 img.src = URL.createObjectURL(fileInput.files[0]);
 img.onload = () => {
  origCtx.clearRect(0,0,640,480);
  origCtx.drawImage(img,0,0,640,480);
 };
};

async function detectUpload(){
 const fd = new FormData();
 fd.append("file", fileInput.files[0]);

 const res = await fetch("/detect/", {method:"POST", body:fd});
 const data = await res.json();

 const img = new Image();
 img.src = "data:image/png;base64," + data.image;
 img.onload = () => {
  const c = canvas.getContext("2d");
  c.clearRect(0,0,640,480);
  c.drawImage(img,0,0,640,480);
 };
}

// ------------------ CAMERA ------------------
const video = document.getElementById("video");
const camCanvas = document.getElementById("camCanvas");
const ctx = camCanvas.getContext("2d");

async function startCam(){
 const stream = await navigator.mediaDevices.getUserMedia({video:true});
 video.srcObject = stream;

 setInterval(async () => {
  const tmp = document.createElement("canvas");
  tmp.width = 320;
  tmp.height = 240;
  tmp.getContext("2d").drawImage(video,0,0,320,240);

  tmp.toBlob(async blob => {
   const fd = new FormData();
   fd.append("file", blob, "frame.png");

   const res = await fetch("/detect/", {method:"POST", body:fd});
   const data = await res.json();

   const img = new Image();
   img.src = "data:image/png;base64," + data.image;
   img.onload = () => {
    ctx.clearRect(0,0,640,480);
    ctx.drawImage(img,0,0,640,480);
   };
  });
 }, 1000);
}

// ------------------ VIDEO UPLOAD ------------------
const videoInput = document.getElementById("videoInput");
const videoOriginal = document.getElementById("videoOriginal");
const videoOutput = document.getElementById("videoOutput");

videoInput.onchange = () => {
 videoOriginal.src = URL.createObjectURL(videoInput.files[0]);
};

async function detectVideo(){
 const fd = new FormData();
 fd.append("file", videoInput.files[0]);

 const res = await fetch("/detect-video/", {
  method:"POST",
  body:fd
 });

 const blob = await res.blob();
 videoOutput.src = URL.createObjectURL(blob);
}
</script>

</body>
</html>
""")
