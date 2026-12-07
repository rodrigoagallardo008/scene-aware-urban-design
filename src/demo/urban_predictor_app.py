import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

# === Urban object list (excluding building/streetlight) ===
URBAN_OBJECTS = [
    "bench", "tree", "planter", "sign", "sidewalk", "curb", "crosswalk",
    "fence", "pole", "traffic light", "lamp", "trash can", "bicycle",
    "balcony", "railing", "statue", "sculpture", "awning", "stairs", "door", "window"
]

# === Example co-occurrence matrix (randomized for demo) ===
# In practice, load this from your computed matrix
np.random.seed(42)
co_occurrence_matrix = np.random.rand(len(URBAN_OBJECTS), len(URBAN_OBJECTS))
np.fill_diagonal(co_occurrence_matrix, 0)
co_occurrence_matrix /= co_occurrence_matrix.max()
index_map = {name: i for i, name in enumerate(URBAN_OBJECTS)}

# === Load Grounding DINO ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_id = "IDEA-Research/grounding-dino-tiny"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)

# === Main prediction function ===
def predict(image):
    pil_img = image.convert("RGB")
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
        return pil_img, "No objects detected."

    result = results[0]
    labels = result["labels"]
    boxes = result["boxes"]

    draw = ImageDraw.Draw(pil_img)
    largest_area = 0
    prominent_object = None
    detected_objects = []

    for label, box in zip(labels, boxes):
        label = label.lower()
        if label not in URBAN_OBJECTS:
            continue

        x0, y0, x1, y1 = map(int, box)
        area = (x1 - x0) * (y1 - y0)
        draw.rectangle([x0, y0, x1, y1], outline="red", width=2)
        draw.text((x0, y0 - 10), label, fill="red")

        detected_objects.append(label)
        if area > largest_area:
            largest_area = area
            prominent_object = label

    if not prominent_object:
        return pil_img, "No urban objects found."

    # Top 5 co-occurring objects
    i = index_map[prominent_object]
    row = co_occurrence_matrix[i]
    top_indices = np.argsort(row)[::-1][:5]
    suggestions = [f"({row[j]:.2f}) {URBAN_OBJECTS[j]}" for j in top_indices if row[j] > 0 and URBAN_OBJECTS[j] != prominent_object]

    explanation = f"Prominent object: '{prominent_object}'\nTop 5 likely co-occurring objects:\n" + "\n".join(suggestions)
    return pil_img, explanation

# === Launch Gradio UI ===
interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Urban Scene Image"),
    outputs=[
        gr.Image(type="pil", label="Detected Objects"),
        gr.Textbox(label=" Object Recommendations")
    ],
    title="Responsive Urban Field",
    description="Upload an image to detect urban objects and get context-aware suggestions based on co-occurrence data."
)

interface.launch(share=False)
