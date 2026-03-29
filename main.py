import cv2
from ultralytics import YOLO
import pygame
import threading
import time
import os
from datetime import datetime
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

# ==============================
# CONFIG
# ==============================

ALARM_FILE = "alarm.mp3"
MODEL_FILE = "yolov8n.pt"

DETECTION_FOLDER = "detections"
LOG_FOLDER = "logs"

ALARM_COOLDOWN = 5

os.makedirs(DETECTION_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)

LOG_FILE = os.path.join(LOG_FOLDER, "detections.txt")

# ==============================
# FAST API
# ==============================

app = FastAPI()

# ==============================
# ALARM
# ==============================

pygame.mixer.init()
pygame.mixer.music.load(ALARM_FILE)

last_alarm_time = 0

def play_alarm():
    global last_alarm_time
    current_time = time.time()

    if current_time - last_alarm_time >= ALARM_COOLDOWN:
        if not pygame.mixer.music.get_busy():
            pygame.mixer.music.play()

        last_alarm_time = current_time

# ==============================
# SAVE DETECTION
# ==============================

def save_detection(frame):

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    image_path = os.path.join(
        DETECTION_FOLDER,
        f"intruder_{timestamp}.jpg"
    )

    cv2.imwrite(image_path, frame)

    with open(LOG_FILE,"a") as f:
        f.write(f"{timestamp} - Person detected\n")

# ==============================
# LOAD MODEL
# ==============================

model = YOLO(MODEL_FILE)

# ==============================
# CAMERA
# ==============================

cap = cv2.VideoCapture(0)

# ==============================
# STREAM FUNCTION
# ==============================

def generate_frames():

    while True:

        success, frame = cap.read()

        if not success:
            break

        results = model(frame)

        person_detected = False

        for r in results[0].boxes.data.tolist():

            x1,y1,x2,y2,score,class_id = r
            class_id = int(class_id)

            if class_id == 0:

                person_detected = True

                x1,y1,x2,y2 = int(x1),int(y1),int(x2),int(y2)

                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),2)

                cv2.putText(
                    frame,
                    "PERSON DETECTED",
                    (x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,0,255),
                    2
                )

        if person_detected:

            threading.Thread(
                target=play_alarm,
                daemon=True
            ).start()

            save_detection(frame)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame +
            b'\r\n'
        )

# ==============================
# ROUTES
# ==============================

@app.get("/")
def home():
    return {"message":"CCTV AI Running"}

@app.get("/video")
def video():
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )
from fastapi import Request
from fastapi.templating import Jinja2Templates

templates = Jinja2Templates(directory="templates")

@app.get("/dashboard")
def dashboard(request: Request):
    return templates.TemplateResponse("dashboard.html", {"request": request})