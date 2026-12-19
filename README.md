# DreamDraw

DreamDraw turns an English text prompt into a **layered, editable SVG illustration** made of flat-coloured vector
shapes. A 420M-parameter set-flow transformer generates the vector paths directly. No raster image is generated,
nothing is traced, and no drawing templates are used at generation time. It runs on an ordinary CPU (about 40 s per
drawing with the default settings) or on a CUDA GPU.

This repository holds the inference code and a local web studio. The model weights are on the Hugging Face Hub at
[leobk/DreamDraw](https://huggingface.co/leobk/DreamDraw); the code downloads them automatically the first time you run
it.

**Current model: DreamDraw v40 R2** (2026-12-19), the official release evaluated in the paper, where its weights are
called v40-D1. Compared with v40 R1 it had 20k more training steps on cleaned data in which most pictures also have a
longer caption that describes their parts. Long, detailed prompts give clear drawings more often; short prompts are
about the same. The code and the file format are unchanged, so an existing copy of this repository downloads the new
weights on its next run. R1 stays available: add `--revision 6106621c11a14c1c9fcd66fae58f9d9b985f4358`.

Paper: *What Improves a Native Vector Illustration Generator? An Empirical Study of a Set-Flow Model Developed under
43 Blind Pairwise Tests* (Bo-Kai Liao, National Taiwan Ocean University). The arXiv link will be added here.

## Examples

![Thirty DreamDraw drawings: animals, objects and food, places, long prompts and harder subjects](docs/gallery.png)

Thirty prompts drawn by v40 R2 with the default settings and seed 1. The list was written before anything was drawn, and
every result is shown: no seed was changed and nothing was left out, so the weak drawings are here too. The last row
holds kinds of prompts that the model often gets wrong. The SVG files are in [`docs/gallery/`](docs/gallery/). To draw
one yourself:

```bash
python -m dreamdraw generate "a red fox" --seed 1 -o fox.svg
```

## How it works

![DreamDraw architecture: offline data pipeline, set-flow transformer and generation steps](docs/architecture.png)

- **(a) Training data (offline only).**
  - A raster teacher (Z-Image-Turbo, Apache-2.0) draws flat illustrations from hand-written caption plans.
  - A vectorizer turns them into fills and outlines at three detail levels.
  - Gates and a VLM judge drop pictures that the path codec cannot represent or that do not show the subject.
  - The VLM also writes a longer caption for most pictures that describes their visible parts.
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
| `--revision` | latest | Revision of the model repository on the Hub, for example an older release. |
| `--device`, `--threads` | `cpu`, up to 8 | Where to run. |

## What to expect

DreamDraw draws single objects, animals, food and simple scenes best, for example "a penguin", "a glass of red wine" or
"a mountain landscape reflected in a lake". People, several interacting subjects, thin tools, icons, text and charts
are weaker.

A long prompt that describes the parts ("a small wooden cabin, with a red roof, two pine trees beside it ...") works too,
but the exact parts, counts and positions are often not followed.

In the paper, a vision-language judge (Qwen3-VL-8B) rated the outputs of v40 R2:

| Share of drawings judged clear | DreamDraw v40 R2 | v40 R1 | OmniSVG-8B | Our teacher + vectorizer (offline) |
|---|---|---|---|---|
| Our 174-image suite of everyday subjects | 86% | 86% | 18% | 91% |
| The external MMSVG-Bench prompts (300) | 32% | 27% | 15% | 70% |
| – its 150 illustration prompts | 34% | 27% | 3% | 67% |
| – its 150 icon prompts | 30% | 28% | 27% | 73% |

- [OmniSVG](https://github.com/OmniSVG/OmniSVG) is an open vision-language model that writes SVG tokens, and MMSVG-Bench is
  its authors' benchmark. On these prompts only ours was clear on 82 and only OmniSVG-8B's on 30 (p < .001).
- The lead comes from illustrations (49 prompts against 2). On icons the two are level (33 against 28, p = .61).
- DreamDraw is smaller: 420M parameters for the generator, 572M with the CLIP model it uses, against 8.6B for OmniSVG-8B.
  Smaller does not mean faster: DreamDraw draws four candidates with 60 steps each, and the speeds were not compared.
- OmniSVG's files are much smaller (median 0.6 KB against 80 KB gzipped) and use exact lines and arcs.
- DreamDraw picks the best of four candidates with CLIP; OmniSVG ran with its default, the first valid drawing.
- The difference between R2 and R1 on MMSVG-Bench is not statistically significant (42 prompts against 28, p = .12).
- The teacher and vectorizer are the source of the training data: the generator recovers only part of what its training
  data show.
- In a blind test of 180 pairs, the developer preferred R2 to R1 29 times and R1 to R2 16 times (p = .07). On the 40 long
  prompts it was 14 to 3 (p = .013), on the 140 short prompts 15 to 13.

The paper shows outputs from best to worst without selection.

The closest earlier work is [Style Customization of Text-to-Vector Generation with Image Diffusion
Priors](https://arxiv.org/abs/2505.10558) (Zhang et al., SIGGRAPH 2025), which also runs a diffusion transformer on path
tokens, with up to 32 paths and a base model trained on black-and-white icons. The paper describes how DreamDraw differs.

Drawings are reproducible on the same machine with the same model and settings. Other CPUs or PyTorch versions can
change some paths slightly.

## What is released

- **This repository:** inference code, the local studio and the command line.
- **Model weights:** [Hugging Face Hub](https://huggingface.co/leobk/DreamDraw): `config.json`, `model.safetensors`
  (EMA weights, fp32), `count_prior.safetensors` and `codec.npz`. `config.json` records the sampler settings, including
  framing, and the SHA-256 of the other files.
- **Blind-test records:** per-test and per-pair records of all 43 blind tests, as ancillary files of the arXiv preprint.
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
docs/                 figures, example sheet and the 30 example SVGs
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
