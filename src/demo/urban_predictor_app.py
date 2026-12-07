import csv
from pathlib import Path

import gradio as gr
import torch
from PIL import ImageDraw
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

# === Urban object list (excluding building/streetlight) ===
URBAN_OBJECTS = [
    "bench", "tree", "planter", "sign", "sidewalk", "curb", "crosswalk",
    "fence", "pole", "traffic light", "lamp", "trash can", "bicycle",
    "balcony", "railing", "statue", "sculpture", "awning", "stairs", "door", "window"
]

def load_partners():
    table = Path(__file__).resolve().parents[2] / "data" / "paper-object-associations.csv"
    with table.open(encoding="utf-8-sig", newline="") as stream:
        return {
            row["Anchor Object"].strip().casefold(): [
                row[f"Embedding {rank}"].strip()
                for rank in range(1, 11)
                if row[f"Embedding {rank}"].strip()
            ]
            for row in csv.DictReader(stream)
        }


PARTNERS = load_partners()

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

    for label, box in zip(labels, boxes):
        label = label.lower()
        if label not in URBAN_OBJECTS:
            continue

        x0, y0, x1, y1 = map(int, box)
        area = (x1 - x0) * (y1 - y0)
        draw.rectangle([x0, y0, x1, y1], outline="red", width=2)
        draw.text((x0, y0 - 10), label, fill="red")

        if area > largest_area:
            largest_area = area
            prominent_object = label

    if not prominent_object:
        return pil_img, "No urban objects found."

    partners = PARTNERS.get(prominent_object, [])[:5]
    if partners:
        explanation = "Anchor: {}\nPartners and scores from the study:\n{}".format(
            prominent_object, "\n".join(partners)
        )
    else:
        explanation = f"Anchor: {prominent_object}\nNo scores for this anchor in the study table."
    return pil_img, explanation

# === Launch Gradio UI ===
interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Urban Scene Image"),
    outputs=[
        gr.Image(type="pil", label="Detected Objects"),
        gr.Textbox(label="Object associations")
    ],
    title="Responsive Urban Field",
    description="The largest detected urban object is the anchor. Scores show how often other objects were paired with it in the study."
)

interface.launch(share=False)
