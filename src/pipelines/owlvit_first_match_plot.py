import zipfile
import io
from PIL import Image
import torch
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from collections import defaultdict
from transformers import OwlViTProcessor, OwlViTForObjectDetection

# Load OWL-ViT
device = torch.device("cpu")
processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32").to(device)
model.eval()

# Urban objects
URBAN_OBJECTS = [
    "bench", "tree", "planter", "streetlight", "sign", "sidewalk", "curb", "crosswalk",
    "road", "fence", "pole", "traffic light", "lamp", "trash can", "bicycle", "building",
    "balcony", "railing", "statue", "sculpture", "awning", "stairs", "door", "window"
]

# Path to ZIP
zip_path = "data/ade20k.zip"

# Init co-occurrence data
co_occurrence = defaultdict(lambda: defaultdict(int))
found = False

# Search for first valid image
with zipfile.ZipFile(zip_path, 'r') as zip_file:
    image_files = [f for f in zip_file.namelist() if f.endswith(".jpg") and "residential_neighborhood" in f]

    for file_name in image_files:
        with zip_file.open(file_name) as image_file:
            image = Image.open(io.BytesIO(image_file.read())).convert("RGB").resize((512, 512))

        prompts = URBAN_OBJECTS + ["person"]
        inputs = processor(images=image, text=prompts, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        target_sizes = torch.tensor([image.size[::-1]])
        results = processor.post_process_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=0.2  # lower this if detection seems sparse
        )[0]

        scores = results["scores"].tolist()
        labels = results["labels"].tolist()
        detected = [prompts[i] for i, s in zip(labels, scores) if s > 0.2]

        # ✅ DEBUG PRINTS
        print("\n--------------------------------------------")
        print(f"🖼️ Image: {file_name}")
        print(f"Detected objects: {detected}")
        print(f"People detected: {detected.count('person')}")

        # Filter if not valid
        if detected.count("person") >= 5:
            found_objects = sorted(set(obj for obj in detected if obj in URBAN_OBJECTS))
            print(f"Urban objects detected: {found_objects}")

            if len(found_objects) >= 2:
                print("✅ First qualifying image found!")
                for i in range(len(found_objects)):
                    for j in range(i + 1, len(found_objects)):
                        a, b = found_objects[i], found_objects[j]
                        co_occurrence[a][b] = 1
                        co_occurrence[b][a] = 1
                found = True
                break

# Build matrix
urban_sorted = sorted(URBAN_OBJECTS)
matrix = pd.DataFrame(0, index=urban_sorted, columns=urban_sorted)

for a in co_occurrence:
    for b in co_occurrence[a]:
        matrix.loc[a, b] = 1
        matrix.loc[b, a] = 1

# Save and plot
plt.figure(figsize=(12, 10))
plt.title("Urban Object Co-occurrence (First Valid Image ≥5 People)")
plt.imshow(matrix, cmap="Greens")
plt.xticks(np.arange(len(urban_sorted)), urban_sorted, rotation=45, ha="right")
plt.yticks(np.arange(len(urban_sorted)), urban_sorted)
plt.colorbar(label="Co-occurrence (1 = present)")
plt.tight_layout()
plt.savefig("first_match_heatmap.png")
plt.show()
