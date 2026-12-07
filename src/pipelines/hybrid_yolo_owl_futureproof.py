import zipfile
import io
from PIL import Image
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from collections import defaultdict
from transformers import OwlViTProcessor, OwlViTForObjectDetection
from ultralytics import YOLO

# === Paths & Models ===
ZIP_PATH = "data/ade20k.zip"

yolo_model = YOLO("yolov8n.pt")
owl_processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
owl_model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32").eval().to("cpu")

URBAN_OBJECTS = [
    "bench", "tree", "planter", "streetlight", "sign", "sidewalk", "curb", "crosswalk",
    "road", "fence", "pole", "traffic light", "lamp", "trash can", "bicycle", "building",
    "balcony", "railing", "statue", "sculpture", "awning", "stairs", "door", "window"
]

co_occurrence = defaultdict(lambda: defaultdict(int))
found = False

with zipfile.ZipFile(ZIP_PATH, 'r') as zip_file:
    image_files = [f for f in zip_file.namelist() if f.endswith(".jpg") and "residential_neighborhood" in f]

    for file_name in image_files:
        with zip_file.open(file_name) as image_file:
            image_bytes = image_file.read()
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((512, 512))

        # --- STEP 1: People detection via YOLOv8 ---
        yolo_results = yolo_model(image)
        people = [cls for cls in yolo_results[0].boxes.cls.tolist() if int(cls) == 0]

        print(f"\n🖼️ {file_name} — People detected: {len(people)}")

        if len(people) >= 5:
            # --- STEP 2: Urban objects detection via OWL-ViT (future-proof) ---
            inputs = owl_processor(images=image, text=URBAN_OBJECTS, return_tensors="pt").to("cpu")
            with torch.no_grad():
                outputs = owl_model(**inputs)

            target_sizes = torch.tensor([image.size[::-1]])
            results = owl_processor.image_processor.post_process_grounded_object_detection(
                outputs=outputs,
                target_sizes=target_sizes,
                text_queries=URBAN_OBJECTS,
                threshold=0.2
            )[0]

            scores = results["scores"].tolist()
            labels = results["labels"].tolist()
            found_objects = sorted(set(URBAN_OBJECTS[i] for i, s in zip(labels, scores) if s > 0.2))

            print(f"🟩 Urban objects: {found_objects}")

            if len(found_objects) >= 2:
                for i in range(len(found_objects)):
                    for j in range(i + 1, len(found_objects)):
                        a, b = found_objects[i], found_objects[j]
                        co_occurrence[a][b] = 1
                        co_occurrence[b][a] = 1
                print("✅ First qualifying image found!")
                found = True
                break

# --- BUILD MATRIX ---
urban_sorted = sorted(URBAN_OBJECTS)
matrix = pd.DataFrame(0, index=urban_sorted, columns=urban_sorted)

for a in co_occurrence:
    for b in co_occurrence[a]:
        matrix.loc[a, b] = 1
        matrix.loc[b, a] = 1

# --- SAVE + PLOT ---
plt.figure(figsize=(12, 10))
plt.title("Urban Object Co-occurrence (YOLOv8 + OWL-ViT, ≥5 People)")
plt.imshow(matrix, cmap="Greens")
plt.xticks(np.arange(len(urban_sorted)), urban_sorted, rotation=45, ha="right")
plt.yticks(np.arange(len(urban_sorted)), urban_sorted)
plt.colorbar(label="Co-occurrence (1 = present)")
plt.tight_layout()
plt.savefig("hybrid_first_match_heatmap.png")
plt.show()
