# Scene-Aware Urban Design

A bench beside a tree suggests shade. Beside a crosswalk, it suggests a place to wait. The study uses object pairings in street photographs to propose changes to public space.

![The street-scene design interface running on a phone.](images/scene-phone-prototype.webp)

## Object associations

Read the [paper’s CSV](data/paper-object-associations.csv) with Python 3. The example uses the standard library.

~~~sh
git clone https://github.com/rodrigoagallardo008/scene-aware-urban-design.git
cd scene-aware-urban-design
python examples/associations.py bench
~~~

For `bench`, the first matches are window (0.25), tree (0.15), and sign (0.15).

## Image demo

Run from the repository root in a fresh Python environment, then open the local address printed by Gradio.

~~~sh
python -m pip install -r src/demo/requirements.txt
python src/demo/urban_predictor_app.py
~~~

Grounding DINO downloads its weights on first use. The demo uses a seeded random matrix for interface testing. The CSV above contains the paper’s associations.

## Analysis scripts

[Annotation analysis](src/analysis/) · [Detection and PCA pipelines](src/pipelines/) · [NeurIPS paper](https://arxiv.org/abs/2511.06201)

Install `requirements.txt` and create `outputs/` before running a pipeline. Depending on the script, inputs are the licensed archive `data/ade20k.zip`, extracted labels under `data/ADE20K_2021_17_01/annotations/training/urban/residential_neighborhood/`, or Cityscapes labels under `data/gtFine/train`.

[Portfolio](https://www.rodrigogallardo.com/sceneawareurbandesign)

**Authors** · Rodrigo Gallardo, Oz Fishman, and Alexander Htet Kyaw. Additional project credit · Takehiko Nagakura.
