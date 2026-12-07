import os
import numpy as np
from PIL import Image
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from cityscapesscripts.helpers.labels import labels

# === CONFIG ===
GT_FINE_PATH = "data/gtFine/train"

# Mapping from label ID to name
id_to_label = {label.id: label.name for label in labels if label.trainId != 255 and not label.ignoreInEval}

# Initialize results
results = []

# Go through each city folder
for city in os.listdir(GT_FINE_PATH):
    city_path = os.path.join(GT_FINE_PATH, city)
    for file in os.listdir(city_path):
        if file.endswith("_labelIds.png"):
            img_path = os.path.join(city_path, file)
            label_img = np.array(Image.open(img_path))
            counts = Counter(label_img.flatten())
            labeled_counts = {id_to_label[k]: v for k, v in counts.items() if k in id_to_label}
            results.append({
                "image": file,
                "city": city,
                "person": labeled_counts.get("person", 0),
                "vehicles": sum(labeled_counts.get(v, 0) for v in ["car", "truck", "bus", "motorcycle"]),
                "bicycles": labeled_counts.get("bicycle", 0),
                "traffic_sign": labeled_counts.get("traffic sign", 0),
                "building": labeled_counts.get("building", 0),
                "counts": labeled_counts
            })

# Convert to DataFrame
df = pd.DataFrame(results)
df["num_people"] = df["person"]

# === PLOT 1: Histogram of People ===
plt.figure()
df["num_people"].hist(bins=30)
plt.title("Distribution of People per Image")
plt.xlabel("Number of Person Pixels")
plt.ylabel("Image Count")
plt.savefig("people_distribution.png")

# === PLOT 2: People vs Vehicles ===
plt.figure()
plt.scatter(df["vehicles"], df["num_people"], alpha=0.5)
plt.xlabel("Vehicle Pixels")
plt.ylabel("Person Pixels")
plt.title("People vs Vehicles per Image")
plt.savefig("people_vs_vehicles.png")

# === PLOT 3: City-wise Average ===
city_group = df.groupby("city")[["num_people", "vehicles"]].mean()
city_group.plot(kind="bar", figsize=(10,6))
plt.title("Average Object Counts per City")
plt.ylabel("Average Pixel Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("city_averages.png")

# === NEW ANALYSIS: Objects in Crowded Images (3+ people) ===

threshold = 3000  # Adjust as needed — ~3000 pixels = 3+ visible people in labelIds
crowded_df = df[df["num_people"] >= threshold]
print(f"Found {len(crowded_df)} crowded images with >= 3 people (by pixel count).")

object_counter = Counter()
for row in crowded_df["counts"]:
    for label, count in row.items():
        if label != "person":
            object_counter[label] += count

# Define objects to exclude (overrepresented or background)
excluded_labels = {"road", "building", "vegetation", "sidewalk", "car", "sky"}

# Create DataFrame and filter
obj_df = pd.DataFrame(object_counter.items(), columns=["object", "pixel_count"])
obj_df = obj_df[~obj_df["object"].isin(excluded_labels)]
obj_df = obj_df.sort_values(by="pixel_count", ascending=False)
obj_df.to_csv("crowded_scene_objects_filtered.csv", index=False)


# === PLOT 4: Objects Found in Crowded Scenes ===
plt.figure(figsize=(12,6))
plt.bar(obj_df["object"], obj_df["pixel_count"])
plt.title("Objects Found in Crowded Scenes (≥3 People)")
plt.xlabel("Object Type")
plt.ylabel("Total Pixel Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("crowded_scene_objects.png")

print("✅ All charts saved! Check your folder.")
