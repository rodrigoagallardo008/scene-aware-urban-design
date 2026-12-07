import zipfile
import io
import os
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import random
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

# === Paths ===
ZIP_PATH = "data/ade20k.zip"
OUTPUT_DIR = "outputs"
HEATMAP_IMG = os.path.join(OUTPUT_DIR, "cumulative_urban_cooccurrence_final.png")

# === Subfolders to Sample From ===
SELECTED_SUBFOLDERS = ["bus_station_outdoor", "campus", "canal_urban", "diner_outdoor", "crosswalk"]

# === Urban Object Filter ===
URBAN_OBJECTS = [
    "bench", "tree", "planter", "sign", "sidewalk", "curb", "crosswalk",
    "fence", "pole", "traffic light", "lamp", "trash can", "bicycle",
    "balcony", "railing", "statue", "sculpture", "awning", "stairs", "door", "window"
]

# === Matrix Setup ===
n = len(URBAN_OBJECTS)
co_occurrence_matrix = np.zeros((n, n), dtype=int)
index_map = {name: i for i, name in enumerate(URBAN_OBJECTS)}
saved_example_count = 0

# === Initialize Grounding DINO on CPU ===
device = torch.device("cpu")
model_id = "IDEA-Research/grounding-dino-tiny"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Process Images ===
max_images = 300
max_examples = 20
qualifying_count = 0

with zipfile.ZipFile(ZIP_PATH, 'r') as zip_file:
    image_files = [
        f for f in zip_file.namelist()
        if f.endswith(".jpg") and any(folder in f for folder in SELECTED_SUBFOLDERS)
    ]
    random.shuffle(image_files)

    for file_name in image_files:
        if qualifying_count >= max_images:
            break

        with zip_file.open(file_name) as img_file:
            img_data = img_file.read()

        pil_img = Image.open(io.BytesIO(img_data)).convert("RGB")
        width, height = pil_img.size

        prompt = ". ".join(URBAN_OBJECTS) + ". person."
        inputs = processor(images=pil_img, text=prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=0.3,
            text_threshold=0.25,
            target_sizes=[(height, width)]
        )

        if not results:
            continue

        result = results[0]
        labels = result["labels"]
        boxes = result["boxes"]

        person_count = sum(1 for label in labels if label.lower() == "person")
        if person_count < 5:
            continue

        detected_urban = [label.lower() for label in labels if label.lower() in URBAN_OBJECTS]

        for i in range(len(detected_urban)):
            for j in range(i + 1, len(detected_urban)):
                a = index_map[detected_urban[i]]
                b = index_map[detected_urban[j]]
                co_occurrence_matrix[a, b] += 1
                co_occurrence_matrix[b, a] += 1

        # === Save sample image with boxes ===
        if saved_example_count < max_examples:
            draw = ImageDraw.Draw(pil_img)
            for label, box in zip(labels, boxes):
                if label.lower() not in URBAN_OBJECTS and label.lower() != "person":
                    continue
                x0, y0, x1, y1 = map(int, box)
                draw.rectangle([x0, y0, x1, y1], outline="red", width=2)
                draw.text((x0, y0 - 10), label, fill="red")

            img_out_path = os.path.join(OUTPUT_DIR, f"example_{saved_example_count+1}.jpg")
            pil_img.save(img_out_path)
            saved_example_count += 1

        qualifying_count += 1

# === Normalize matrix to [0, 1] for heatmap display ===
normalized_matrix = co_occurrence_matrix / np.max(co_occurrence_matrix) if np.max(co_occurrence_matrix) > 0 else co_occurrence_matrix

# === Plot Cumulative Heatmap ===
plt.figure(figsize=(12, 10))
sns.heatmap(
    normalized_matrix,
    xticklabels=URBAN_OBJECTS,
    yticklabels=URBAN_OBJECTS,
    cmap="Reds",  # white (0) to red (1)
    linewidths=0.5,
    linecolor='gray',
    square=True,
    cbar=True,
    vmin=0,
    vmax=1
)
plt.title("Cumulative Co-occurrence of Urban Objects\n(300 Scenes, Selected Folders, ≥5 People)")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(HEATMAP_IMG)
plt.close()

print(f"\n✅ Saved heatmap: {HEATMAP_IMG}")
print(f"✅ Saved {saved_example_count} example images in: {OUTPUT_DIR}")

# === Print Co-occurrence Probabilities per Object ===
print("\n🔍 Object Co-occurrence Probabilities (normalized per object):\n")

for i, obj in enumerate(URBAN_OBJECTS):
    row_sum = np.sum(co_occurrence_matrix[i])
    if row_sum == 0:
        continue
    probabilities = co_occurrence_matrix[i] / row_sum
    sorted_indices = np.argsort(probabilities)[::-1]
    related_items = [
        f"({probabilities[j]:.2f}) {URBAN_OBJECTS[j]}"
        for j in sorted_indices if i != j and probabilities[j] > 0
    ]
    print(f"{obj}: {', '.join(related_items[:10])}")
