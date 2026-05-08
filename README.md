# **Demo link **
            **Demo Video:** https://drive.google.com/file/d/1Ec3poxGx_Wo5VCP3o6kxsxKnvFXdOUlX/view?usp=drive_link

            **Public Video Source:** https://www.youtube.com/watch?v=MAm0RLQpYas

**Live Hosted Project:** https://colab.research.google.com/drive/1WqaGIisGGqLOVvG3Jzcv4nfSI5fZUgZP?usp=sharing

# Multi-Object Detection & Persistent ID Tracking

> **Assignment:** AI / Computer Vision / Data Science  
> **Task:** Detect subjects in public sports/event footage and maintain stable unique IDs across all frames.
> **YouTube vedio | Public Video Source:** https://www.youtube.com/watch?v=MAm0RLQpYas
---

## Table of Contents
1. [Overview](#overview)
2. [Installation](#installation)
3. [Dependencies](#dependencies)
4. [How to Run](#how-to-run)
5. [Pipeline Architecture](#pipeline-architecture)
6. [Assumptions](#assumptions)
7. [Limitations](#limitations)
8. [Model & Tracker Choices](#model--tracker-choices)

---

## Overview

This pipeline:
1. Opens any publicly available sports/event video.
2. Runs **YOLOv8** (or falls back to OpenCV HOG) on each frame to detect persons/vehicles.
3. Passes detections to a custom **IoU-based multi-object tracker** that assigns and maintains unique persistent IDs.
4. Writes a fully annotated output video with bounding boxes, ID labels, and motion trails.

---

## Installation

```bash
# 1. Clone / unzip the project
cd multi-object-tracking

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### GPU (optional but faster)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install ultralytics
```

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `ultralytics` | ≥ 8.0 | YOLOv8 detection |
| `opencv-python` | ≥ 4.8 | Video I/O, annotation |
| `numpy` | ≥ 1.24 | Numerical ops, IoU |
| `matplotlib` | ≥ 3.7 | Notebook plots |
| `torch` | ≥ 2.0 | YOLO backend (auto-installed) |

All listed in `requirements.txt`.

---

## How to Run

### Option A — Command Line
```bash
python tracker.py \
  --source  path/to/your_video.mp4 \
  --output  output/tracked.mp4 \
  --model   yolov8n.pt \
  --conf    0.40 \
  --iou     0.30 \
  --max-age 30
```

| Flag | Default | Description |
|---|---|---|
| `--source` | **required** | Input video path or webcam index (`0`) |
| `--output` | `output/tracked.mp4` | Where to save annotated video |
| `--model` | `yolov8n.pt` | YOLO variant: `n` (fast) → `x` (accurate) |
| `--conf` | `0.40` | Detection confidence threshold |
| `--iou` | `0.30` | IoU threshold for track-detection matching |
| `--max-age` | `30` | Frames a lost track stays alive (memory window) |
| `--skip` | `0` | Skip N frames between processed ones (CPU speedup) |
| `--max-frames` | `None` | Process only first N frames |

### Option B — Jupyter Notebook
```bash
jupyter notebook tracking_notebook.ipynb
```
Fill in `VIDEO_SOURCE` in Cell 3 and run all cells.

---

## Pipeline Architecture

```
Input Video
    │
    ▼
┌─────────────────────┐
│   Frame Reader      │  OpenCV VideoCapture
└────────┬────────────┘
         │ raw frame
         ▼
┌─────────────────────┐
│   YOLOv8 Detector   │  ultralytics YOLO(model)
│   (or HOG fallback) │  → list of (x1,y1,x2,y2, conf, class)
└────────┬────────────┘
         │ detections
         ▼
┌─────────────────────┐
│   IoU Tracker       │  Custom ByteTrack-style greedy assignment
│                     │  → list of Track(id, bbox, history …)
└────────┬────────────┘
         │ tracks
         ▼
┌─────────────────────┐
│   Annotator         │  Draws boxes, ID labels, centroid trails, HUD
└────────┬────────────┘
         │ annotated frame
         ▼
Output Video (mp4v)
```

### ID Stability Mechanism
- `max_age` (default 30 frames) keeps a track alive even when the detector misses it (occlusion, motion blur).  
- IoU greedy matching always prefers the highest-overlap detection, preventing ID swaps between nearby subjects.  
- Each new unmatched detection gets the next available integer ID; IDs are never reused.

---

## Assumptions

1. The video contains **persons** as primary subjects (COCO class 0). Vehicles (classes 1–7) and sports balls (class 32) are also tracked if present.
2. Camera may move (pan/zoom) — IoU matching handles this gracefully because boxes shift together.
3. A `max_age` of 30 frames (~1 second at 30fps) is sufficient for brief occlusions. Increase for longer occlusions.
4. YOLOv8n (`yolov8n.pt`) auto-downloads on first run (~6 MB). Internet required once.
5. Processing is done **frame-by-frame** (not batched) to keep memory low.

---

## Limitations

- **Full occlusion > 1 second**: if a subject is hidden longer than `max_age` frames, they receive a new ID when they reappear.
- **Similar appearance + crossing paths**: IoU-only matching can swap IDs if two subjects exchange positions while overlapping. A re-ID embedding model (e.g., Deep SORT) would mitigate this.
- **Speed**: YOLOv8n on CPU ≈ 5–15 fps. Use `--skip 1` to halve load, or switch to GPU.
- **Non-person objects**: only COCO classes are detected; custom-trained models needed for domain-specific objects.

---

## Model & Tracker Choices

### Detector — YOLOv8n
- State-of-the-art real-time object detector; excellent person detection on COCO.
- `n` (nano) variant balances speed and accuracy for CPU use.
- Upgrade to `yolov8s` or `yolov8m` for better small-object detection.

### Tracker — Custom IoU Greedy (ByteTrack-inspired)
- No external tracking library required → zero additional dependencies.
- IoU-based matching is robust to rapid movement and partial occlusion.
- `max_age` memory window handles brief disappearances without ID reassignment.
- Simple, interpretable, and easy to tune with two hyperparameters (`iou_threshold`, `max_age`).

### Why not Deep SORT / StrongSORT?
- They require a separate Re-ID model (ResNet/ViT) which adds ≈100 MB+ and GPU dependency.
- For the scope of this assignment, IoU tracking achieves excellent results on sports footage where subjects are consistently visible.
- The architecture is designed to be modular: swapping in Deep SORT is a one-class change.
