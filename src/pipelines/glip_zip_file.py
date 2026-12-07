import zipfile
import io
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
import matplotlib.pyplot as plt
import pandas as pd
from collections import defaultdict
import numpy as np

# Define urban objects to look for
URBAN_OBJECTS = [
    "bench", "tree", "planter", "streetlight", "sign", "sidewalk", "curb", "crosswalk",
    "road", "fence", "pole", "traffic light", "lamp", "trash can", "bicycle", "building",
    "balcony", "railing", "statue", "sculpture", "awning", "stairs", "door", "window"
]

# Placeholder for object detection (GLIP would be loaded here if available)
# For demonstration, simulate object detections
def fake_glip_detect(image, object_list):
    import random
    detected = set(random.sample(object_list + ["person"] * 10, k=random.randint(3, 10)))
    return detected

# Path to ZIP file
zip_path = "data/ade20k.zip"

# Initialize co-occurrence matrix
co_occurrence = defaultdict(lambda: defaultdict(int))

# Open and process images from ZIP
with zipfile.ZipFile(zip_path, 'r') as zip_file:
    image_files = [f for f in zip_file.namelist() if f.endswith(".jpg") and "residential_neighborhood" in f]

    for file_name in image_files[:50]:  # Limit for demo
        with zip_file.open(file_name) as image_file:
            image_data = image_file.read()
            image = Image.open(io.BytesIO(image_data)).convert("RGB")

            detected_objects = fake_glip_detect(image, URBAN_OBJECTS)
            if list(detected_objects).count("person") < 5:
                continue

            # Filter only urban objects
            filtered = sorted(set(detected_objects) & set(URBAN_OBJECTS))
            if len(filtered) < 2:
                continue

            for i in range(len(filtered)):
                for j in range(i + 1, len(filtered)):
                    a, b = filtered[i], filtered[j]
                    co_occurrence[a][b] += 1
                    co_occurrence[b][a] += 1

# Convert to DataFrame
urban_sorted = sorted(URBAN_OBJECTS)
matrix = pd.DataFrame(0, index=urban_sorted, columns=urban_sorted)

for a in co_occurrence:
    for b in co_occurrence[a]:
        matrix.loc[a, b] = co_occurrence[a][b]

# Display matrix
print(matrix.to_string())

# Plot heatmap
plt.figure(figsize=(12, 10))
plt.title("Urban Object Co-Occurrence Matrix (Simulated GLIP)")
plt.imshow(matrix, cmap="Blues")
plt.xticks(ticks=np.arange(len(urban_sorted)), labels=urban_sorted, rotation=45, ha="right")
plt.yticks(ticks=np.arange(len(urban_sorted)), labels=urban_sorted)
plt.colorbar(label="Frequency")
plt.tight_layout()
plt.show()
