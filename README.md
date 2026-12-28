# Matrix-Game 2.0 Local Toolkit

English | [简体中文](README.zh-CN.md)

[![DOI (code, all versions)](https://zenodo.org/badge/DOI/10.5281/zenodo.25718214.svg)](https://doi.org/10.5281/zenodo.25718214)
[![DOI (report)](https://zenodo.org/badge/DOI/10.5281/zenodo.25718385.svg)](https://doi.org/10.5281/zenodo.25718385)

Local interactive, LoRA fine-tuning, and GameWorldScore evaluation toolkit for Matrix-Game 2.0.

Unofficial toolkit: not affiliated with, endorsed by, or sponsored by SkyworkAI or the Matrix-Game authors.

![Interactive demo](assets/interactive-demo.gif)

## Capabilities

- Keyboard and mouse per-block interaction: supports `w/s/a/d` movement, `i/k/j/l` camera control, action combinations, and scripted smoke tests.
- LoRA training and merge: provides 40-step smoke training, a zero-learning-rate control, adapter merge, and key-layout validation.
- GameWorldScore evaluation: covers 6/7 dimensions, archiving per-video JSON, logs, representative videos, and metric plots.
- Reproducible upstream: pins Matrix-Game commit `51913b2bfa78a6d54de912b8348b1d318f4d36e2` and applies environment and training adaptation patches via `patches/`.

## Measured Results

On an RTX 5090 Laptop 24 GB, base and 40-step LoRA merged weights were evaluated on an adapted subset of 7 initial images and 13 actions. After deduplication, the two checkpoints share 294 unique evaluation videos; the 6 available dimensions yield 7 readings.

| Metric | base | merged | merged−base |
|:--|--:|--:|--:|
| `temporal_consistency` | 0.9694 | 0.9698 | +0.0004 |
| `aesthetic_quality` | 0.5360 | 0.5362 | +0.0002 |
| `imaging_quality` | 0.6640 | 0.6642 | +0.0002 |
| `motion_smoothness` | 0.9782 | 0.9786 | +0.0004 |
| `scenario_consistency` | 0.8673 | 0.8695 | +0.0021 |
| `action_control` keyboard | 0.9876 | 0.9872 | -0.0004 |
| `action_control` camera | 0.9423 | 0.9443 | +0.0020 |

The exact difference for `scenario_consistency` is `0.002144135814`, or `+0.0021` at 4 decimal places. These differences are very small, and there were no repeated experiments or significance tests, so they cannot be interpreted as capability improvements. `object_consistency` was not tested due to dependency compatibility issues; it is not a low score.

![Metric delta between base and merged](assets/metric-delta.svg)

See the [public evidence directory](docs/assets/world-models-20261203/) and [manifest.json](docs/assets/world-models-20261203/manifest.json) for per-video results, training logs, and integrity manifests; see the [closure report](docs/closure-report.md) for full limitations and reproduction notes.

## A/B Representative Excerpts

The image below compares base and LoRA merged weights using the same image, same seed, and same action sequence, **showing only the first 2 seconds as a representative excerpt** to confirm the merge path and visual change; it does not represent the complete 3.75-second video or overall evaluation conclusions.

![Base vs LoRA, 2-second excerpt](assets/lora-ab.gif)

Full MP4s:

- [base-0000.mp4](docs/assets/world-models-20261203/media/base-0000.mp4)
- [lora-0000.mp4](docs/assets/world-models-20261203/media/lora-0000.mp4)

## Quickstart

Requires an NVIDIA GPU, about 24 GB of VRAM, and a CUDA 13.0 runtime. The measured inference environment is Python 3.12.14 and the evaluation environment is Python 3.10.22; the two must be installed separately to avoid conflicts between GameWorldScore's older dependencies and the inference environment.

### 1. Install Inference Dependencies and Prepare Upstream

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements/inference.txt
make setup
make models
make test
```

`make setup` clones the pinned commit and applies patches; `make models` downloads the public Matrix-Game 2.0 weights; `make test` runs CPU unit tests.

### 2. Train, Merge, and Interact

```bash
make train IMAGES="assets/lora-training/characters/*.png"
.venv/bin/python tools/merge_lora.py
.venv/bin/python tools/run_interactive.py --frames 12 --scripted "w l;w;a j;d i"
```

`IMAGES` is a space-separated list of image files, not a directory; this uses the 17 publicly released character training images in this repository, and can be replaced with other actual file paths. The original training set has 18 images in total, with 1 additional image not publicly released; see [assets/lora-training/](assets/lora-training/). `make train` runs 40-step LoRA smoke training by default and records VRAM usage; the merged checkpoint can be loaded directly by the interactive entry point. Artifacts are written to `outputs/` and `models/Matrix-Game-2.0/lora_card_style/`.

### 3. Generate Evaluation Videos and Run Scoring

```bash
python3.10 -m venv .venv-bench
.venv-bench/bin/python -m pip install -r requirements/eval.txt
bash tools/run-bench-compare.sh
make eval
```

`tools/run-bench-compare.sh` generates base and merged 7×13 action videos and mirror videos; `make eval` runs the 6 available dimensions on these videos in `outputs/`, with results written to `outputs/eval-compare/` by default. `WORK_DIR` and `EVAL_OUT` can be used to change the input and output directories. `make eval` only scores; it does not generate videos. The generation script validates the complete expected filenames for each arm in an isolated staging directory (counts are computed dynamically from the actual PNG inputs), and only publishes videos after all checks pass; if any arm fails or artifacts are missing, the previous results are kept. The evaluation script also stages first, and only after all six arms produce fresh, finite metric JSON with complete metrics does it publish `EVAL_OUT` via a backup swap on the same filesystem, keeping the last successful result on failure.

## Directory Structure

```text
.
├── README.md
├── README.zh-CN.md
├── Makefile
├── LICENSE
├── NOTICE
├── requirements/
│   ├── inference.txt
│   └── eval.txt
├── scripts/
│   ├── setup_upstream.sh
│   └── download_models.sh
├── tools/
│   ├── run_interactive.py
│   ├── run-lora-smoke.sh
│   ├── train_style_lora.py
│   ├── merge_lora.py
│   ├── run-bench-compare.sh
│   └── run-eval-compare.sh
├── patches/
├── assets/                         # README GIFs and static images
│   └── lora-training/              # Public 17 LoRA training character images and generation script
├── docs/
│   ├── closure-report.md
│   └── assets/world-models-20261203/ # Per-video evidence, logs, MP4s, and manifests
├── upstream/                       # Generated by make setup
├── models/                         # Generated by make models
└── outputs/                        # Interaction, training, and evaluation artifacts
```

## Limitations

- Training is only a single-seed, 40-step smoke run; it does not represent completed training or completed style transfer.
- The training set actually has 18 images; this repository publicly releases 17 character images and the generation script, while `works-fox.png` is not public (the style reference source is not recorded), so the LoRA A/B cannot be fully reproduced by third parties.
- The original composition commands for the README's two GIFs are not archived; `scripts/rebuild_readme_gifs.sh` can rebuild them from archived MP4s into a temporary directory (with dimensions, duration, and frame count matching the existing GIFs), and the existing GIFs have not been replaced.
- Evaluation uses the 7×13 adapted subset; the official 32×76 full protocol was not run.
- Only 6/7 dimensions are available; `object_consistency` was not tested.
- There are no repeated experiments, statistical intervals, or significance tests, so small score differences must not be written as improvements.
- Warm generation runs at about 9.6 fps, below the 12 fps real-time playback threshold; cold start and VAE compilation costs are additional.
- High `action_control` scores only show that the current action condition is followed; they do not indicate long-horizon memory, object permanence, or general world modeling capability.

## License

Project code is licensed under MIT, see `LICENSE`. Upstream Matrix-Game license and third-party asset notices are in `NOTICE`.
