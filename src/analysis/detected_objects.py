from ultralytics import YOLO
import cv2

# Load model
model = YOLO("yolov8n.pt")

# Path to the previously saved image
IMAGE_PATH = "outputs/first_yolo_people_match.jpg"

# Urban object categories (filter list)
URBAN_OBJECTS = [
    "bench", "tree", "planter", "streetlight", "sign", "sidewalk", "curb", "crosswalk",
    "road", "fence", "pole", "traffic light", "lamp", "trash can", "bicycle", "building",
    "balcony", "railing", "statue", "sculpture", "awning", "stairs", "door", "window"
]

# Load image
img = cv2.imread(IMAGE_PATH)

# Run detection
results = model(img)
detected_class_ids = results[0].boxes.cls.tolist()
class_names = [results[0].names[int(i)] for i in detected_class_ids]

# Filter for urban objects
found_urban_objects = sorted(set([name for name in class_names if name in URBAN_OBJECTS]))

# Output
print(f"✅ Urban objects detected in the scene:")
for obj in found_urban_objects:
    print(f" - {obj}")
