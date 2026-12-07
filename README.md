# Scene-Aware Urban Design

A bench under a tree offers shade. Place the same bench beside a crosswalk and it becomes a place to wait. This project studies how objects occur together in street photographs and uses those relationships to propose changes to a public space.

![The street-scene design interface running on a phone.](images/scene-phone-prototype.webp)

The published Queens example follows a photograph through object detection, selection of an object pair, and a design recommendation. The research archive contains multiple detection and co-occurrence pipelines. The archived Python experiments and the paper’s object-association table are included below. [NeurIPS Creative AI paper](https://arxiv.org/abs/2511.06201)

**Authors** · Rodrigo Gallardo, Oz Fishman, and Alexander Htet Kyaw. Additional project credit · Takehiko Nagakura.

[Illustrated project on Rodrigo Gallardo’s portfolio](https://www.rodrigogallardo.com/sceneawareurbandesign)

## Try the paper data

Run this from a terminal with Git and Python 3. The example reads the included CSV using the Python standard library.

~~~sh
git clone https://github.com/rodrigoagallardo008/scene-aware-urban-design.git
cd scene-aware-urban-design
python examples/associations.py bench
~~~

The first three results are window (0.25), tree (0.15), and sign (0.15). Replace `bench` with `tree` to compare the rankings.

To run the image demo from this directory, use a fresh Python environment. The first launch downloads the model weights.

~~~sh
python -m pip install -r src/demo/requirements.txt
python src/demo/urban_predictor_app.py
~~~

Open the local address printed by Gradio.

## Running the archived analysis

Start in the repository root. [The CSV](data/paper-object-associations.csv) can be inspected without installing a model. Its bench row starts with window (0.25), tree (0.15), and sign (0.15).

```python
import csv
from pathlib import Path

with Path("data/paper-object-associations.csv").open(encoding="utf-8-sig") as f:
    bench = next(row for row in csv.DictReader(f) if row["Anchor Object"] == "bench")
print(bench["Embedding 1"], bench["Embedding 2"], bench["Embedding 3"])
```

| Source | Inputs and outputs |
| --- | --- |
| [Annotation analysis](src/analysis/) | Counts labeled objects and co-occurrences. Cityscapes scripts read `data/gtFine/train`. The ADE20K annotation script reads the extracted residential-neighborhood labels. |
| [Detection pipelines](src/pipelines/) | Experiments with YOLO, OWL-ViT, and other detectors. The [PCA and graph script](src/pipelines/urban_pca_graph.py) samples urban folders in an ADE20K ZIP and writes figures to `outputs/`. |
| [Interactive demo](src/demo/urban_predictor_app.py) | Launches a local Gradio interface with Grounding DINO. Its association scores come from a seeded random matrix for interface testing. The paper’s archived associations are in the CSV above. |

For the model experiments, create a Python environment, install `requirements.txt`, and create an `outputs` directory. Place your licensed ADE20K archive at `data/ade20k.zip` or extract its labels under `data/ADE20K_2021_17_01/annotations/training/urban/residential_neighborhood/`, depending on the script. Obtain Cityscapes training labels separately. The detectors download their model weights on first use. Run individual files from the repository root, for example `python src/pipelines/urban_pca_graph.py`. The scripts preserve the different course experiments; their results depend on the selected images, model weights, and software versions.
