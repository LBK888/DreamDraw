# DreamDraw

DreamDraw turns an English text prompt into a **layered, editable SVG illustration**: filled colour regions plus pen
strokes. A 420M-parameter set-flow transformer generates the vector paths directly. No raster image is generated,
nothing is traced, and no drawing templates are used at generation time. It runs on an ordinary CPU (about 40 s per
drawing with the default settings) or on a CUDA GPU.

This repository holds the inference code and a local web studio. The model weights are on the Hugging Face Hub at
[leobk/DreamDraw](https://huggingface.co/leobk/DreamDraw); the code downloads them automatically the first time you run
it.

**Current model: DreamDraw v40 R1** (2026-12-16): the v37-LE weights, with the chosen drawing fitted to the canvas after
selection (see below). It is the model evaluated in the paper.

Paper: *What Improves a Native Vector Illustration Generator? An Empirical Study of a Set-Flow Model Developed under
42 Blind Pairwise Tests* (Bo-Kai Liao, National Taiwan Ocean University). The arXiv link will be added here.

## How it works

![DreamDraw architecture: offline data pipeline, set-flow transformer and generation steps](docs/architecture.png)

- **(a) Training data (offline only).**
  - A raster teacher (Z-Image-Turbo, Apache-2.0) draws flat illustrations from hand-written caption plans.
  - A vectorizer turns them into fills and outlines at three detail levels.
  - Gates and a VLM judge drop pictures that the path codec cannot represent or that do not show the subject.
  - Each path becomes a 75-number token.
  - The teacher is never used when you generate a drawing.
- **(b) Model.** A permutation-equivariant transformer (24 blocks, width 1024) is trained by rectified flow. It turns
  a set of noise tokens into path tokens, conditioned on CLIP ViT-B/32 text features. One token is one fill or stroke:
  - existence, fill or stroke, open or closed;
  - centre, size, line width and colour;
  - 64 PCA shape coefficients and a depth layer.
- **(c) Generation.** These are the steps this repository runs:
  1. A small prior picks how many paths each candidate gets.
  2. The flow is solved in 60 Euler steps with classifier-free guidance 6.
  3. Four candidates are decoded to SVG, and CLIP picks the one whose own vector rendering best matches the prompt.
  4. If the chosen drawing runs off the canvas, it is scaled down (to no less than 80%) and shifted so that it fits.
     This needs no extra model evaluation.
  5. Isolated stray specks are removed.

  The figure's first box shows the translator used in our own studio for Chinese prompts. The public studio reads
  English prompts directly.

## Quick start

You need Python 3.10 or newer and about 2.5 GB of free disk space (1.7 GB for the model, 0.6 GB for CLIP).

**Windows:** download or clone this repository and double-click `start-studio.bat`. The first run creates a `.venv`
folder, installs the requirements and downloads the model. Your browser then opens the studio.

**Any system:**

```bash
git clone https://github.com/LBK888/DreamDraw
cd DreamDraw
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m dreamdraw studio
```

The studio opens at `http://127.0.0.1:8765`, or at another free port if 8765 is taken. It only listens on your own
computer. On Linux, `pip install torch` installs a large CUDA build by default. For CPU only, install torch first from
`https://download.pytorch.org/whl/cpu`.

### Using a GPU

Install a CUDA build of PyTorch ([pytorch.org](https://pytorch.org/get-started/locally/)), then add `--device cuda`:

```bash
python -m dreamdraw studio --device cuda
```

## Command line

```bash
python -m dreamdraw generate "a teddy bear" --seed 1 -o teddy.svg
```

This writes `teddy.svg` and `teddy.json`; the JSON holds the paths and all settings. Options:

| Option | Default | Meaning |
|---|---|---|
| `--seed` | `1` | Any text or number. The same seed and settings give the same drawing. |
| `--steps` | `60` | ODE steps (4–200). 30 is faster and a little rougher. |
| `--cfg` | `6` | Text guidance (classifier-free guidance). |
| `--level` | from the text | Detail: `0` simple sketch, `1` medium drawing, `2` detailed illustration. |
| `--candidates` | `4` | Drawings made per prompt; CLIP picks one. Fewer is faster. |
| `--no-fit-frame` | off | Keep a drawing that runs off the canvas as it is (no scaling or shifting). |
| `--model` | released model | A local model folder, or another Hugging Face repository id. |
| `--device`, `--threads` | `cpu`, up to 8 | Where to run. |

## What to expect

DreamDraw draws single objects, animals, food and simple scenes best, for example "a penguin", "a glass of red wine" or
"a mountain landscape reflected in a lake". People, several interacting subjects, thin tools, icons, text and charts
are weaker.

In the paper, a vision-language judge (Qwen3-VL-8B) rated the outputs of v40 R1:

- **Our 174-image suite:** 86% of drawings were clear, against 18% for OmniSVG-8B.
- **The external MMSVG-Bench prompts (300):**
  - 27% of drawings were clear, against 15% for OmniSVG-8B (68 prompts where only ours was clear, 30 where only
    OmniSVG-8B's was; p < .001).
  - The judge named the subject in 42% of drawings, against 17% for OmniSVG-8B.
- Our offline teacher followed by our vectorizer, the source of the training data, reaches 70% clear on MMSVG-Bench:
  the generator recovers only part of what its training data show.

The paper shows outputs from best to worst without selection.

Drawings are reproducible on the same machine with the same model and settings. Other CPUs or PyTorch versions can
change some paths slightly.

## What is released

- **This repository:** inference code, the local studio and the command line.
- **Model weights:** [Hugging Face Hub](https://huggingface.co/leobk/DreamDraw): `config.json`, `model.safetensors`
  (EMA weights, fp32), `count_prior.safetensors` and `codec.npz`. `config.json` records the sampler settings, including
  framing, and the SHA-256 of the other files.
- **Blind-test records:** per-test and per-pair records of all 42 blind tests, as ancillary files of the arXiv preprint.
- **Not released:** training code, training data and the offline teacher pipeline.

## Repository layout

```
dreamdraw/
  engine.py           prompt -> path count -> flow sampling -> candidates -> SVG
  framing.py          fits the chosen drawing to the canvas when it runs off the edge
  cli.py, hub.py      command line; model download from the Hugging Face Hub
  models/             set-flow transformer, path-token codec, count prior, CLIP text features
  geometry/layered.py drawings, SVG export, preview rendering, stray-piece cleanup
  studio/             local web studio (server.py, ui.html, ui.js)
docs/architecture.png
```

## Licence

DreamDraw (this code and the model weights) is released under the
[Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
You may share and adapt it for any purpose, including commercially, as long as you give appropriate credit and
indicate changes. A suitable credit line is:

> DreamDraw by Bo-Kai Liao, https://github.com/LBK888/DreamDraw, CC BY 4.0

The CLIP weights (OpenAI, MIT licence) are not part of this release; `open_clip` downloads them from the Hugging Face
Hub.

## Contact

Bo-Kai Liao, Department of Aquaculture, National Taiwan Ocean University, Keelung, Taiwan
([liaobk@email.ntou.edu.tw](mailto:liaobk@email.ntou.edu.tw)).
