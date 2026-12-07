import zipfile
import io
from PIL import Image
import torch
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from collections import defaultdict
from transformers import OwlViTProcessor, OwlViTForObjectDetection

# ==== SETUP ====

# Path to your ZIP file
ZIP_PATH = "data/ade20k.zip"

# List of urban objects to detect
URBAN_OBJECTS = [
    "bench", "tree", "planter", "streetlight", "sign", "sidewalk", "curb", "crosswalk",
    "road", "fence", "pole", "traffic light", "lamp", "trash can", "bicycle", "building",
    "balcony", "railing", "statue", "sculpture", "awning", "stairs", "door", "window"
]

# Load OWL-ViT model
device = torch.device("cpu")
processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32").to(device)
model.eval()

# Co-occurrence tracker
co_occurrence = defaultdict(lambda: defaultdict(int))


# ==== IMAGE PROCESSING ====

with zipfile.ZipFile(ZIP_PATH, 'r') as zip_file:
    # Get list of images in the residential_neighborhood folder
    image_files = [
        f for f in zip_file.namelist()
        if f.endswith(".jpg") and "residential_neighborhood" in f
    ]

    for file_name in image_files[:10]:  # Adjust number to control load
        with zip_file.open(file_name) as image_file:
            image = Image.open(io.BytesIO(image_file.read())).convert("RGB")
            image = image.resize((512, 512))  # Reduce size for memory

        # Detect objects with OWL-ViT
        prompts = URBAN_OBJECTS + ["person"]
        inputs = processor(images=image, text=prompts, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        target_sizes = torch.tensor([image.size[::-1]])
        results = processor.post_process(outputs=outputs, target_sizes=target_sizes)[0]

        scores = results["scores"].tolist()
        labels = results["labels"].tolist()
        detected = [prompts[i] for i, s in zip(labels, scores) if s > 0.2]

        if detected.count("person") < 5:
            continue

        # Get unique urban objects in the scene
        found = sorted(set(obj for obj in detected if obj in URBAN_OBJECTS))
        if len(found) < 2:
            continue

        # Update binary co-occurrence
        for i in range(len(found)):
            for j in range(i + 1, len(found)):
                a, b = found[i], found[j]
                co_occurrence[a][b] += 1
                co_occurrence[b][a] += 1

        # Clear memory
        del image, inputs, outputs, results
        torch.cuda.empty_cache()


# ==== BUILD MATRIX ====

urban_sorted = sorted(URBAN_OBJECTS)
matrix = pd.DataFrame(0, index=urban_sorted, columns=urban_sorted)

for a in co_occurrence:
    for b in co_occurrence[a]:
        matrix.loc[a, b] = 1
        matrix.loc[b, a] = 1

# Save matrix
matrix.to_csv("binary_urban_cooccurrence.csv")

# ==== PLOT HEATMAP ====

plt.figure(figsize=(12, 10))
plt.title("Urban Object Co-occurrence (Scenes with ≥5 People)")
plt.imshow(matrix, cmap="Greens")
plt.xticks(np.arange(len(urban_sorted)), urban_sorted, rotation=45, ha="right")
plt.yticks(np.arange(len(urban_sorted)), urban_sorted)
plt.colorbar(label="Co-occurrence (1 = present)")
plt.tight_layout()
plt.show()
