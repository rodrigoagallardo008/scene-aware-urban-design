import zipfile
import io
from PIL import Image
import torch
from ultralytics import YOLO
import cv2
import numpy as np
import os

# === Configuration ===
ZIP_PATH = "data/ade20k.zip"
OUTPUT_PATH = "outputs/first_yolo_people_match.jpg"

# Load YOLOv8 (nano for speed)
model = YOLO("yolov8n.pt")

# Ensure output directory exists
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# Scan ZIP
with zipfile.ZipFile(ZIP_PATH, 'r') as zip_file:
    image_files = [
        f for f in zip_file.namelist()
        if f.endswith(".jpg") and "residential_neighborhood" in f
    ]

    for file_name in image_files:
        with zip_file.open(file_name) as img_file:
            img_data = img_file.read()

        # Load image
        pil_img = Image.open(io.BytesIO(img_data)).convert("RGB")
        cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        # Run detection
        results = model(cv_img)
        boxes = results[0].boxes
        person_boxes = [box for box in boxes if int(box.cls) == 0]

        print(f"🖼️ {file_name} — People detected: {len(person_boxes)}")

        if len(person_boxes) >= 5:
            for box in person_boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(cv_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(cv_img, "person", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 0), 1, cv2.LINE_AA)

            # Save output
            cv2.imwrite(OUTPUT_PATH, cv_img)
            print(f"✅ Saved to: {OUTPUT_PATH}")
            break
