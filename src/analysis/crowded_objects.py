import os
import numpy as np
from PIL import Image
from collections import Counter
import matplotlib.pyplot as plt

from cityscapesscripts.helpers.labels import labels

# === CONFIG ===
GT_FINE_PATH = "data/gtFine/train"
threshold = 3000  # Pixel threshold for 3+ people
excluded_labels = {"road", "building", "vegetation", "sidewalk", "car", "sky", "pole","terrain" }

# Label ID to name mapping
id_to_label = {label.id: label.name for label in labels if label.trainId != 255 and not label.ignoreInEval}

# Loop through each city folder
for city in os.listdir(GT_FINE_PATH):
    city_path = os.path.join(GT_FINE_PATH, city)
    if not os.path.isdir(city_path):
        continue

    print(f"🔍 Processing city: {city}")
    results = []

    for file in os.listdir(city_path):
        if file.endswith("_labelIds.png"):
            img_path = os.path.join(city_path, file)
            label_img = np.array(Image.open(img_path))
            counts = Counter(label_img.flatten())
            labeled_counts = {id_to_label[k]: v for k, v in counts.items() if k in id_to_label}
            person_pixels = labeled_counts.get("person", 0)

            if person_pixels >= threshold:
                results.append(labeled_counts)

    # Aggregate object counts for crowded scenes
    obj_counter = Counter()
    for row in results:
        for label, count in row.items():
            if label != "person" and label not in excluded_labels:
                obj_counter[label] += count

    if not obj_counter:
        print(f"⚠️  No crowded scenes found in {city}. Skipping plot.")
        continue

    # Plot
    obj_items = sorted(obj_counter.items(), key=lambda x: x[1], reverse=True)
    objects, pixel_counts = zip(*obj_items)

    plt.figure(figsize=(10,6))
    plt.bar(objects, pixel_counts)
    plt.title(f"Filtered Objects in Crowded Scenes — {city.capitalize()}")
    plt.xlabel("Object Type")
    plt.ylabel("Total Pixel Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"crowded_scene_objects_filtered_{city}.png")
    plt.close()

    print(f"✅ Saved: crowded_scene_objects_filtered_{city}.png")
