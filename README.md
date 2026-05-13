# BLIP Radar Caption

Synthetic radar range-Doppler captioning pipeline built around BLIP. The project generates physically feasible target trajectories, renders radar range-Doppler (RD) maps, fine-tunes a BLIP captioning model, and evaluates generated captions with radar-aware semantic metrics.

## Overview

This repository contains four main stages:

1. Generate feasible target motion paths with constant-velocity, piecewise, stop-go, and arc motion patterns.
2. Convert target states into synthetic RD map images and JSONL caption datasets.
3. Fine-tune `Salesforce/blip-image-captioning-base` on the generated RD-caption pairs.
4. Evaluate model outputs with count, direction, motion, distance, clutter, and scenario-summary metrics.

The generated RD map images and matching caption JSONL files are included in this repository for direct training and evaluation. Model checkpoints and experiment outputs are still treated as reproducible artifacts rather than source files.

## Repository Layout

```text
.
|-- generate_feasible_truths.py      # Minimal Stone Soup trajectory-generation example
|-- generate_mainwhole_dataset.py    # Main synthetic trajectory, RD image, and JSONL dataset generator
|-- train_radar_blip_new.py          # BLIP fine-tuning script with semantic auxiliary losses
|-- eval_val.py                      # Validation/evaluation script for generated captions
|-- radar_semantics.py               # Shared semantic parsing utilities for training labels
|-- Metric_to_image.py               # Optional plotting utility for evaluation metrics
|-- requirements.txt                 # Python dependencies
`-- README.md
```

Generated artifacts are written to:

```text
dataset_out/
|-- scenarios/   # Per-scenario ground-truth JSON files
|-- rd/          # Rendered RD map PNG images
`-- jsonl/       # train/val/test JSONL files

outputs/
`-- blip-radar-caption/
    |-- final/          # Fine-tuned BLIP checkpoint
    `-- eval_semantic/  # Evaluation outputs and metrics
```

Committed dataset contents:

```text
dataset_out/rd/      # 12,000 PNG RD maps, about 1.06 GiB
dataset_out/jsonl/   # train/val/test captions, about 7.2 MiB
```

## Installation

Python 3.9+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dataset Generation

Run the main generator:

```bash
python generate_mainwhole_dataset.py
```

By default, this creates 1,000 scenarios with 12 frames per scenario. Each frame contains:

- an RD map image under `dataset_out/rd/<scenario_id>/`
- a frame-level caption
- scenario-level metadata such as target count, clutter level, and summary text
- train/validation/test split records under `dataset_out/jsonl/`

The smaller `generate_feasible_truths.py` script is a minimal example for generating feasible Stone Soup ground-truth paths.

## Training

After generating the dataset, fine-tune BLIP with:

```bash
python train_radar_blip_new.py
```

The script uses:

- `dataset_out/jsonl/train.jsonl`
- `dataset_out/jsonl/val.jsonl`
- RD images referenced by the JSONL files
- `radar_semantics.py` for semantic labels and auxiliary losses

The final checkpoint is saved to:

```text
outputs/blip-radar-caption/final/
```

## Evaluation

Evaluate the fine-tuned checkpoint on the validation split:

```bash
python eval_val.py
```

The evaluator writes:

```text
outputs/blip-radar-caption/eval_semantic/
|-- metrics.json
|-- metrics.txt
`-- predictions.jsonl
```

Reported metrics include target-count accuracy, relaxed direction and motion F1, distance-presence recall, triplet-presence recall, and scenario-summary semantic accuracy.

## Data and Checkpoint Policy

The RD maps and corresponding caption splits are committed so the training and evaluation scripts can run without regenerating the dataset first. The committed dataset is about 1.07 GiB total:

- `dataset_out/rd/`: 12,000 PNG RD maps, about 1.06 GiB
- `dataset_out/jsonl/`: train/val/test JSONL caption files, about 7.2 MiB

Keep the following out of Git because they are generated or can become much larger:

- `dataset_out/scenarios/`
- `outputs/`
- model checkpoints such as `*.pt`, `*.pth`, `*.ckpt`, `*.bin`, and `*.safetensors`

## Recommended Files to Commit

Core files:

```text
README.md
requirements.txt
.gitignore
generate_feasible_truths.py
generate_mainwhole_dataset.py
train_radar_blip_new.py
eval_val.py
radar_semantics.py
Metric_to_image.py
```

Optional legacy or helper scripts, if still needed:

```text
particles_to_rd.py
generate_particles.py
truth_to_scenario_json.py
compile_scenario.py
step3_build_groundtruth.py
infer.py
```

Avoid committing:

```text
dataset_out/scenarios/
outputs/
__pycache__/
.venv/
*.pt
*.pth
*.bin
*.safetensors
```

## Citation

If this project is used in academic work, please cite the repository and the original BLIP model/paper.
