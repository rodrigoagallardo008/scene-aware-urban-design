# Scene-Aware Urban Design

A bench beside a tree suggests shade. Beside a crosswalk, it suggests a place to wait. The study uses object pairings in street photographs to propose changes to public space.

![The street-scene design interface running on a phone.](images/scene-phone-prototype.webp)

## Object associations

An **anchor** is the object you start from. Each score is the share of that anchor’s recorded partner counts in roughly 900 ADE20K street scenes. For example, trees account for 15% of the recorded pairings with benches. Starting from trees instead, benches account for 4% of their pairings. [Scored pairs](data/paper-object-associations.csv) · [Counting method](https://arxiv.org/html/2511.06201v1#S3.SS2)

| Anchor | Highest-scoring partners |
| --- | --- |
| Bench | Window (0.25), tree (0.15), sign (0.15) |
| Tree | Traffic light (0.13), window (0.11), sidewalk (0.08) |

In the Queens pilot, a participant selected **bench + tree**. The vision-language model used the pair and the site photograph to propose five additions, including a chess table. The scores describe objects already seen together. The chess table was a design proposal.

Look up any anchor with Python 3.

~~~sh
git clone https://github.com/rodrigoagallardo008/scene-aware-urban-design.git
cd scene-aware-urban-design
python examples/associations.py bench
~~~

## Image demo

Run from the repository root in a fresh Python environment, then open the local address printed by Gradio.

~~~sh
python -m pip install -r src/demo/requirements.txt
python src/demo/urban_predictor_app.py
~~~

Grounding DINO downloads its weights on first use. The demo takes the largest detected urban object as the anchor and displays up to five partners from the same CSV.

## Analysis scripts

[Annotation analysis](src/analysis/) · [Detection and PCA pipelines](src/pipelines/) · [NeurIPS paper](https://arxiv.org/abs/2511.06201)

Install `requirements.txt` and create `outputs/` before running a pipeline. Depending on the script, inputs are the licensed archive `data/ade20k.zip`, extracted labels under `data/ADE20K_2021_17_01/annotations/training/urban/residential_neighborhood/`, or Cityscapes labels under `data/gtFine/train`.

[Portfolio](https://www.rodrigogallardo.com/sceneawareurbandesign)

**Authors** · Rodrigo Gallardo, Oz Fishman, and Alexander Htet Kyaw. Additional project credit · Takehiko Nagakura.
