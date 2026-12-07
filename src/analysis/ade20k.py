import os
import json
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Top 25 urban object categories (normalized labels)
URBAN_OBJECTS = {
    "bench",
    "tree",
    "planter",
    "streetlight",
    "signboard",
    "sidewalk",
    "curb",
    "crosswalk",
    "road",
    "fence",
    "pole",
    "traffic light",
    "lamp",
    "trash can",
    "bicycle",
    "building",
    "balcony",
    "railing",
    "statue",
    "sculpture",
    "awning",
    "stairs",
    "door",
    "window"
}

# Normalize alternative ADE20K labels to match
LABEL_MAP = {
    "trash can": {"ashcan, trash can, garbage can, wastebin, ash bin"},
    "bicycle": {"bicycle, bike, wheel, cycle"},
    "building": {"building, edifice"},
    "signboard": {"signboard, sign"},
    "streetlight": {"streetlight, street lamp"},
    "traffic light": {"traffic light, traffic signal, stoplight"},
    "sidewalk": {"sidewalk, pavement"},
    "sculpture": {"sculpture", "statue"},
    "stairs": {"stairway, staircase", "stairs, steps", "step, stair"},
    "lamp": {"lamp", "light, light source"},
    "pole": {"pole"},
    "bench": {"bench"},
    "tree": {"tree"},
    "planter": {"pot, flowerpot", "plant, flora, plant life"},
    "curb": {"curb, curbing, kerb"},
    "crosswalk": {"crosswalk"},
    "road": {"road, route"},
    "fence": {"fence, fencing"},
    "balcony": {"balcony"},
    "awning": {"awning, sunshade, sunblind"},
    "railing": {"railing"},
    "door": {"door", "double door"},
    "window": {"window", "pane"},
    "statue": {"statue"},
}

# Convert LABEL_MAP to a reverse lookup table
REVERSE_LABEL_MAP = {}
for unified, variants in LABEL_MAP.items():
    for variant in variants:
        REVERSE_LABEL_MAP[variant.lower()] = unified

# Your annotation folder path
ANNOTATION_FOLDER = "data/ADE20K_2021_17_01/annotations/training/urban/residential_neighborhood"

# Co-occurrence matrix dictionary
co_occurrence = defaultdict(lambda: defaultdict(int))

# Analyze annotation files
for filename in os.listdir(ANNOTATION_FOLDER):
    if not filename.endswith(".json"):
        continue

    filepath = os.path.join(ANNOTATION_FOLDER, filename)
    with open(filepath, 'r') as f:
        data = json.load(f)

    objects = data.get("objects", [])
    labels = []

    # Collect normalized labels
    for obj in objects:
        raw_label = obj['name'].lower()
        unified_label = None
        for variant, unified in REVERSE_LABEL_MAP.items():
            if variant in raw_label:
                unified_label = unified
                break
        if unified_label:
            labels.append(unified_label)
        elif raw_label == "person":
            labels.append("person")

    # Filter by person count
    if labels.count("person") < 5:
        continue

    # Filter for urban objects only
    found = sorted(set(label for label in labels if label in URBAN_OBJECTS))

    if len(found) < 2:
        continue

    # Update co-occurrence matrix
    for i in range(len(found)):
        for j in range(i + 1, len(found)):
            a, b = found[i], found[j]
            co_occurrence[a][b] += 1
            co_occurrence[b][a] += 1

# Build pandas matrix
urban_sorted = sorted(URBAN_OBJECTS)
matrix = pd.DataFrame(0, index=urban_sorted, columns=urban_sorted)

for a in co_occurrence:
    for b in co_occurrence[a]:
        matrix.loc[a, b] = co_occurrence[a][b]

# Save matrix
matrix.to_csv("urban_cooccurrence_matrix.csv")

# Visualize
plt.figure(figsize=(12, 10))
plt.title("Urban Landscape Object Co-Occurrence")
plt.imshow(matrix, cmap="Blues")
plt.xticks(ticks=np.arange(len(urban_sorted)), labels=urban_sorted, rotation=45, ha="right")
plt.yticks(ticks=np.arange(len(urban_sorted)), labels=urban_sorted)
plt.colorbar(label="Frequency")
plt.tight_layout()
plt.show()
