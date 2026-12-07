import zipfile
import io
import cv2
import os
import numpy as np
from PIL import Image
from ultralytics import YOLO
import matplotlib.pyplot as plt
import seaborn as sns

# === Paths ===
ZIP_PATH = "data/ade20k.zip"
OUTPUT_DIR = "outputs"
HEATMAP_IMG = os.path.join(OUTPUT_DIR, "cumulative_urban_cooccurrence.png")

# === Urban Object Filter ===
URBAN_OBJECTS = [
    "bench", "tree", "planter", "streetlight", "sign", "sidewalk", "curb", "crosswalk",
    "road", "fence", "pole", "traffic light", "lamp", "trash can", "bicycle", "building",
    "balcony", "railing", "statue", "sculpture", "awning", "stairs", "door", "window"
]

# === Init YOLOv8 ===
model = YOLO("yolov8n.pt")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Matrix Setup ===
n = len(URBAN_OBJECTS)
co_occurrence_matrix = np.zeros((n, n), dtype=int)
index_map = {name: i for i, name in enumerate(URBAN_OBJECTS)}

# === STEP: Scan first 100 qualifying images ===
qualifying_count = 0
max_images = 100

with zipfile.ZipFile(ZIP_PATH, 'r') as zip_file:
    image_files = [
        f for f in zip_file.namelist()
        if f.endswith(".jpg") and "residential_neighborhood" in f
    ]

    for file_name in image_files:
        if qualifying_count >= max_images:
            break

        with zip_file.open(file_name) as img_file:
            img_data = img_file.read()

        pil_img = Image.open(io.BytesIO(img_data)).convert("RGB")
        cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        results = model(cv_img)
        boxes = results[0].boxes
        names = results[0].names

        person_count = sum(1 for box in boxes if int(box.cls) == 0)
        if person_count < 5:
            continue

        detected_urban = []
        for box in boxes:
            class_id = int(box.cls)
            class_name = names[class_id]
            if class_name in URBAN_OBJECTS:
                detected_urban.append(class_name)

        print(f"🖼️ {file_name} — People: {person_count} | Urban objects: {detected_urban}")

        for i in range(len(detected_urban)):
            for j in range(i + 1, len(detected_urban)):
                a = index_map[detected_urban[i]]
                b = index_map[detected_urban[j]]
                co_occurrence_matrix[a, b] += 1
                co_occurrence_matrix[b, a] += 1

        qualifying_count += 1

# === Normalize matrix to [0, 1] for better heatmap contrast ===
if np.max(co_occurrence_matrix) > 0:
    normalized_matrix = co_occurrence_matrix / np.max(co_occurrence_matrix)
else:
    normalized_matrix = co_occurrence_matrix

# === Plot Cumulative Heatmap ===
plt.figure(figsize=(12, 10))
sns.heatmap(normalized_matrix, xticklabels=URBAN_OBJECTS, yticklabels=URBAN_OBJECTS,
            cmap="YlOrRd", linewidths=0.5, linecolor='gray', square=True, cbar=True)
plt.title("Cumulative Co-occurrence of Urban Objects (100 Scenes with ≥5 People)")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(HEATMAP_IMG)
plt.close()
print(f"✅ Saved cumulative heatmap: {HEATMAP_IMG}")
