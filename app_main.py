import cv2
import base64
import webbrowser
import threading
import logging

import torch
import numpy as np
import torch.nn as nn

from PIL import Image
from flask import Flask, request, jsonify, render_template_string
from torchvision import models, transforms
from ultralytics import YOLO

# =========================================================
# CONFIG
# =========================================================

YOLO_PATH = "tea_detect.pt"
MOBI_PATH = "tea_mobilenet.pth"

CLASS_NAMES = [
    "harvestable",
    "not_ready"
]

CONF_THRESHOLD = 0.4

# =========================================================
# FLASK
# =========================================================

app = Flask(__name__)

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

classifier = None
detector = None

# =========================================================
# PREPROCESS
# =========================================================

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# =========================================================
# LOAD MODELS
# =========================================================

def load_models():

    global classifier, detector

    classifier = models.mobilenet_v3_small(
        weights=None
    )

    classifier.classifier[3] = nn.Linear(
        classifier.classifier[3].in_features,
        2
    )

    classifier.load_state_dict(
        torch.load(
            MOBI_PATH,
            map_location=device
        )
    )

    classifier.to(device)

    classifier.eval()

    detector = YOLO(YOLO_PATH)

# =========================================================
# CLASSIFY
# =========================================================

def classify_crop(crop):

    pil = Image.fromarray(
        cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    )

    tensor = preprocess(pil).unsqueeze(0).to(device)

    with torch.inference_mode():

        output = classifier(tensor)

        probs = torch.softmax(output, dim=1)

        _, pred = torch.max(probs, 1)

    return pred.item()

# =========================================================
# CHECK DUPLICATE BOX
# =========================================================

def is_duplicate(box1, box2, threshold=0.7):

    x1, y1, x2, y2 = box1
    a1, b1, a2, b2 = box2

    inter_x1 = max(x1, a1)
    inter_y1 = max(y1, b1)

    inter_x2 = min(x2, a2)
    inter_y2 = min(y2, b2)

    inter_area = max(
        0,
        inter_x2 - inter_x1
    ) * max(
        0,
        inter_y2 - inter_y1
    )

    area1 = (x2 - x1) * (y2 - y1)
    area2 = (a2 - a1) * (b2 - b1)

    union = area1 + area2 - inter_area

    if union == 0:
        return False

    iou = inter_area / union

    return iou > threshold

# =========================================================
# PROCESS IMAGE
# =========================================================

def process_image(frame):

    output = frame.copy()

    results = detector(
        frame,
        conf=CONF_THRESHOLD,
        iou=0.45,
        verbose=False
    )

    result = results[0]

    if result.boxes is None:

        return output

    h_img, w_img = frame.shape[:2]

    saved_boxes = []

    for box in result.boxes:

        try:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            x1 = max(0, x1)
            y1 = max(0, y1)

            x2 = min(w_img, x2)
            y2 = min(h_img, y2)

            current_box = (
                x1,
                y1,
                x2,
                y2
            )

            duplicated = False

            for old_box in saved_boxes:

                if is_duplicate(
                    current_box,
                    old_box
                ):
                    duplicated = True
                    break

            if duplicated:
                continue

            saved_boxes.append(current_box)

            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            class_id = classify_crop(crop)

            label = CLASS_NAMES[class_id]

            # GREEN
            if label == "harvestable":

                color = (0, 255, 120)
                text = "Harvest"

            # RED
            else:

                color = (0, 0, 255)
                text = "Not Ready"

            # DRAW BOX
            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                color,
                3
            )

            # TEXT SIZE
            (w, h), _ = cv2.getTextSize(
                text,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                2
            )

            # TEXT BACKGROUND
            cv2.rectangle(
                output,
                (x1, y1 - 38),
                (x1 + w + 15, y1),
                color,
                -1
            )

            # TEXT
            cv2.putText(
                output,
                text,
                (x1 + 6, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

        except:
            continue

    return output

# =========================================================
# HTML
# =========================================================

HTML_TEMPLATE = """

<!DOCTYPE html>
<html lang="vi">

<head>

<meta charset="UTF-8">

<meta name="viewport"
      content="width=device-width, initial-scale=1.0">

<title>TeaBud AI</title>

<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap"
      rel="stylesheet">

<style>

*{
    margin:0;
    padding:0;
    box-sizing:border-box;
}

body{

    font-family:'Inter',sans-serif;

    background:
    linear-gradient(
        135deg,
        #dbeafe 0%,
        #eef7ff 100%
    );

    height:100vh;

    overflow:hidden;

    color:#1e293b;
}

.container{

    width:100%;

    height:100vh;

    padding:18px;

    display:flex;

    flex-direction:column;
}

.header{

    text-align:center;

    margin-bottom:16px;
}

.logo{

    font-size:54px;
}

.title{

    font-size:38px;

    font-weight:800;

    color:#065f46;
}

.subtitle{

    margin-top:5px;

    color:#64748b;

    font-size:15px;
}

.grid{

    flex:1;

    display:grid;

    grid-template-columns:50% 50%;

    gap:18px;

    width:100%;
}

.card{

    background:rgba(255,255,255,0.82);

    backdrop-filter:blur(10px);

    border-radius:24px;

    padding:18px;

    height:100%;

    display:flex;

    flex-direction:column;

    box-shadow:
    0 10px 30px rgba(0,0,0,0.08);
}

.card-title{

    font-size:23px;

    font-weight:700;

    margin-bottom:14px;
}

.upload-box{

    flex:1;

    border:3px dashed #cbd5e1;

    border-radius:22px;

    display:flex;

    align-items:center;

    justify-content:center;

    position:relative;

    overflow:hidden;

    cursor:pointer;

    background:#f8fafc;

    transition:0.3s;
}

.upload-box:hover{

    border-color:#10b981;

    background:#ecfdf5;
}

.upload-box input{

    position:absolute;

    inset:0;

    opacity:0;

    cursor:pointer;
}

.upload-content{

    text-align:center;
}

.upload-content h2{

    margin-top:12px;

    font-size:24px;
}

.upload-content p{

    margin-top:8px;

    color:#64748b;
}

.preview-image,
.result-image{

    width:100%;

    height:100%;

    max-height:420px;

    object-fit:contain;

    border-radius:18px;
}

.btn{

    width:100%;

    margin-top:16px;

    padding:15px;

    border:none;

    border-radius:16px;

    background:
    linear-gradient(
        135deg,
        #10b981,
        #059669
    );

    color:white;

    font-size:18px;

    font-weight:700;

    cursor:pointer;

    transition:0.3s;
}

.btn:hover{

    transform:translateY(-2px);

    box-shadow:
    0 10px 25px rgba(16,185,129,0.35);
}

.btn:disabled{

    opacity:0.5;

    cursor:not-allowed;
}

.loader{

    width:48px;

    height:48px;

    border:5px solid #dbeafe;

    border-top-color:#10b981;

    border-radius:50%;

    animation:spin 1s linear infinite;

    margin:20px auto;

    display:none;
}

@keyframes spin{

    to{
        transform:rotate(360deg);
    }
}

.hidden{
    display:none;
}

.result-area{

    flex:1;

    display:flex;

    align-items:center;

    justify-content:center;

    flex-direction:column;

    overflow:hidden;
}

.empty{

    text-align:center;

    color:#94a3b8;
}

.empty h2{

    margin-top:14px;

    font-size:28px;
}

.empty p{

    margin-top:6px;

    font-size:15px;
}

.legend{

    margin-top:14px;

    background:#f8fafc;

    border-radius:18px;

    padding:16px;

    border:1px solid #dbeafe;
}

.legend h3{

    margin-bottom:10px;
}

.legend-item{

    display:flex;

    align-items:center;

    gap:12px;

    margin-bottom:10px;
}

.dot{

    width:16px;

    height:16px;

    border-radius:50%;
}

.green{

    background:#22c55e;
}

.red{

    background:#ef4444;
}

.error{

    margin-top:16px;

    background:#fee2e2;

    color:#dc2626;

    padding:14px;

    border-radius:14px;
}

@media(max-width:1000px){

    body{
        overflow:auto;
    }

    .grid{
        grid-template-columns:1fr;
    }

    .container{
        height:auto;
    }
}

</style>

</head>

<body>

<div class="container">

    <div class="header">

        <div class="logo">🍃</div>

        <div class="title">
            TeaBud AI
        </div>

        <div class="subtitle">
            Hệ thống phát hiện búp chè cần thu hoạch
        </div>

    </div>

    <div class="grid">

        <!-- LEFT -->

        <div class="card">

            <div class="card-title">
                📤 Tải ảnh
            </div>

            <label class="upload-box">

                <input type="file"
                       id="fileInput"
                       accept="image/*">

                <div class="upload-content"
                     id="uploadContent">

                    <div style="font-size:80px">
                        📷
                    </div>

                    <h2>Chọn ảnh búp chè</h2>

                    <p>PNG, JPG, JPEG</p>

                </div>

                <img id="previewImage"
                     class="preview-image hidden">

            </label>

            <button class="btn"
                    id="analyzeBtn"
                    disabled>

                🔍 Phân tích ảnh

            </button>

            <div class="loader"
                 id="loader"></div>

            <div class="error hidden"
                 id="errorBox"></div>

        </div>

        <!-- RIGHT -->

        <div class="card">

            <div class="card-title">
                📊 Kết quả
            </div>

            <div class="result-area">

                <div id="emptyState"
                     class="empty">

                    <div style="font-size:90px">
                        🌿
                    </div>

                    <h2>Chưa có kết quả</h2>

                    <p>Tải ảnh để bắt đầu phân tích</p>

                </div>

                <img id="resultImage"
                     class="result-image hidden">

            </div>

            <div class="legend">

                <h3>📌 Chú thích</h3>

                <div class="legend-item">

                    <div class="dot green"></div>

                    <span>Harvest: Thu hoạch được</span>

                </div>

                <div class="legend-item">

                    <div class="dot red"></div>

                    <span>Not Ready: Chưa thu hoạch được</span>

                </div>

            </div>

        </div>

    </div>

</div>

<script>

const fileInput =
    document.getElementById('fileInput')

const previewImage =
    document.getElementById('previewImage')

const uploadContent =
    document.getElementById('uploadContent')

const analyzeBtn =
    document.getElementById('analyzeBtn')

const loader =
    document.getElementById('loader')

const resultImage =
    document.getElementById('resultImage')

const emptyState =
    document.getElementById('emptyState')

const errorBox =
    document.getElementById('errorBox')

let selectedFile = null

fileInput.addEventListener('change', e => {

    const file = e.target.files[0]

    if(!file) return

    selectedFile = file

    const reader = new FileReader()

    reader.onload = function(ev){

        previewImage.src = ev.target.result

        previewImage.classList.remove('hidden')

        uploadContent.classList.add('hidden')

        analyzeBtn.disabled = false
    }

    reader.readAsDataURL(file)
})

analyzeBtn.addEventListener('click', async () => {

    if(!selectedFile) return

    loader.style.display = 'block'

    analyzeBtn.disabled = true

    errorBox.classList.add('hidden')

    const formData = new FormData()

    formData.append('image', selectedFile)

    try{

        const response = await fetch(
            '/analyze',
            {
                method:'POST',
                body:formData
            }
        )

        const data = await response.json()

        if(data.error){

            throw new Error(data.error)
        }

        resultImage.src =
            `data:image/jpeg;base64,${data.image}`

        resultImage.classList.remove('hidden')

        emptyState.classList.add('hidden')
    }

    catch(err){

        errorBox.innerText =
            '❌ ' + err.message

        errorBox.classList.remove('hidden')
    }

    finally{

        loader.style.display = 'none'

        analyzeBtn.disabled = false
    }
})

</script>

</body>
</html>

"""

# =========================================================
# ROUTES
# =========================================================

@app.route("/")
def index():

    return render_template_string(
        HTML_TEMPLATE
    )

@app.route("/analyze", methods=["POST"])
def analyze():

    if "image" not in request.files:

        return jsonify({
            "error": "Không tìm thấy ảnh!"
        })

    file = request.files["image"]

    file_bytes = np.frombuffer(
        file.read(),
        np.uint8
    )

    frame = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if frame is None:

        return jsonify({
            "error": "Không đọc được ảnh!"
        })

    output_frame = process_image(frame)

    _, buffer = cv2.imencode(
        ".jpg",
        output_frame,
        [cv2.IMWRITE_JPEG_QUALITY, 90]
    )

    image_base64 = base64.b64encode(
        buffer
    ).decode("utf-8")

    return jsonify({
        "image": image_base64
    })

# =========================================================
# AUTO OPEN CHROME
# =========================================================

def open_browser():

    webbrowser.open(
        "http://127.0.0.1:5000"
    )

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    load_models()

    log = logging.getLogger("werkzeug")
    log.disabled = True

    threading.Timer(
        1.2,
        open_browser
    ).start()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )