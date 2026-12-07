import zipfile
import io
import os
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import random
import networkx as nx
from sklearn.decomposition import PCA
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

# === Paths ===
ZIP_PATH = "data/ade20k.zip"
OUTPUT_DIR = "outputs"
HEATMAP_IMG = os.path.join(OUTPUT_DIR, "cumulative_urban_cooccurrence_final.png")
PCA_IMG = os.path.join(OUTPUT_DIR, "pca_urban_objects.png")
GRAPH_IMG = os.path.join(OUTPUT_DIR, "network_urban_objects.png")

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

# === Normalize matrix ===
normalized_matrix = co_occurrence_matrix / np.max(co_occurrence_matrix) if np.max(co_occurrence_matrix) > 0 else co_occurrence_matrix

# === Save Heatmap ===
plt.figure(figsize=(12, 10))
sns.heatmap(
    normalized_matrix,
    xticklabels=URBAN_OBJECTS,
    yticklabels=URBAN_OBJECTS,
    cmap="Reds",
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

# === Save PCA Projection ===
pca = PCA(n_components=2)
pca_coords = pca.fit_transform(co_occurrence_matrix)

plt.figure(figsize=(10, 8))
for i, label in enumerate(URBAN_OBJECTS):
    x, y = pca_coords[i]
    plt.scatter(x, y)
    plt.text(x + 0.01, y + 0.01, label, fontsize=9)
plt.title("PCA of Urban Object Co-occurrence")
plt.axis('off')
plt.tight_layout()
plt.savefig(PCA_IMG)
plt.close()

# === Save Network Graph ===
G = nx.Graph()
for i, obj in enumerate(URBAN_OBJECTS):
    G.add_node(obj)

threshold = 0.2
for i in range(n):
    for j in range(i + 1, n):
        weight = normalized_matrix[i, j]
        if weight > threshold:
            G.add_edge(URBAN_OBJECTS[i], URBAN_OBJECTS[j], weight=weight)

plt.figure(figsize=(12, 10))
pos = nx.spring_layout(G, seed=42)
edges = G.edges(data=True)
weights = [d["weight"] * 5 for (u, v, d) in edges]

nx.draw(
    G, pos,
    with_labels=True,
    node_size=600,
    font_size=9,
    edge_color=weights,
    edge_cmap=plt.cm.Reds,
    width=weights
)
plt.title("Urban Object Co-occurrence Network Graph")
plt.tight_layout()
plt.savefig(GRAPH_IMG)
plt.close()

# === Report ===
print(f"\n✅ Saved heatmap: {HEATMAP_IMG}")
print(f"✅ Saved PCA plot: {PCA_IMG}")
print(f"✅ Saved network graph: {GRAPH_IMG}")
print(f"✅ Saved {saved_example_count} example images in: {OUTPUT_DIR}")
