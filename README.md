# MemoTrainer

A PyQt6 desktop GUI for training, converting and deploying computer vision models powered by [MemoLib](https://pypi.org/project/memolib/) — classification, detection, semantic segmentation, anomaly detection and OCR text recognition in one place.

## Features

- **5 tasks, 15 models** — Classify, Detect, Segment, Anomaly, Recognize (OCR)
- **Train tab** — pick task → model in the sidebar, edit parameters grouped by category (Training, Scheduler, DataPaths, Augmentation, …)
- **Named configs** — Save / Delete / Reset named YAML configs per model (`Configs/<Model>/`)
- **Job queue** — queue multiple training jobs, run them sequentially; pause / resume the queue, clear pending jobs, remove single jobs
- **Live log panel** — real-time training output with a live metrics bar, auto-scroll, Clear / Copy / Open; logs auto-saved to `Logs/YYYY/MM/DD/`
- **History tab** — browse runs in `TrainResult/` with creation time, latest checkpoint and running status; filter, open folder, remove run
- **Convert tab** — export trained `.pth` weights to TensorRT engines (`.trt`, optional FP16) for DinoUperNet and Dinomaly
- **Dataset Convert tab** — convert AnyLabeling / LabelMe annotations to DinoUperNet (semantic masks), RF-DETR (YOLO instance-seg) and YOLO detect formats
- **Standalone scripts** — inference scripts and weight converters (ONNX / OpenVINO / TensorRT), see [Scripts](#scripts)

## Supported Models

| Task | Models |
|------|--------|
| Classify | PPLCNet, YOLO-Cls, EfficientNet |
| Detect | YOLO-Det, RFDETR-Det |
| Segment | YOLO-Seg, RFDETR-Seg, DinoUperNet, DinoV3ConvNextUperNet, DinoV3PMT, HRNet, FlashInternImageMask2Former |
| Anomaly | DinomalyV2 |
| Recognize (OCR) | PPOCRv5ServerRec, PPOCRv5MobileRec |

## Requirements

- Python 3.11 (Windows x64)
- Windows 10 / 11
- NVIDIA GPU with CUDA 12.9 support
- NVIDIA Driver ≥ 570.x

## Installation

```bash
git clone https://github.com/NghiaKTHP/MemoTrainer.git
cd MemoTrainer

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt

# requirements.txt pulls in the CPU-only torch from PyPI (as a dependency of
# ultralytics / rfdetr / timm ...). Remove it and install the CUDA 12.9 build:
pip uninstall -y torch torchvision
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu129
```

Check that the CUDA build is active (should print `...+cu129 True`):

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### Optional dependencies

| Feature | Extra packages |
|---------|----------------|
| FlashInternImageMask2Former | `mmcv==2.2.0` and `DCNv4` built with CUDA ops for your exact torch + CUDA version, plus `mmengine`, `mmsegmentation`, `mmdet` |
| Convert tab / TensorRT converters | `tensorrt`, `torch_tensorrt` matching your torch version |

### Pretrained weights

Pretrained weights are not stored in git — place them under `Weights/`:

```
Weights/
├── MetaWeights/        # DINOv3 pretrain (dinov3_vit*_pretrain_*.pth, dinov3_convnext_*_pretrain_*.pth)
├── FlashInternImage/   # FlashInternImage / Mask2Former ADE20K checkpoints
└── PaddleWeights/      # ppocrv5_{server,mobile}_rec.pth (+ *_dict.txt, already in repo)
```

DinoV3ConvNextUperNet, DinoV3PMT and FlashInternImageMask2Former read their pretrained files from `Weights/MetaWeights/` (or `MetaWeightsDir` in the config) — make sure the matching file exists before training. DinoUperNet downloads its DINOv2 backbone through `torch.hub` on first use (internet required once).

## Usage

```bash
python main.py
```

1. **Train tab** — select a task and model in the sidebar, or load a saved config from the dropdown
2. Set the dataset path and training parameters
3. Click **▶ Start Training** or **+ Queue** to add the job to the queue
4. Monitor live output and metrics in the log panel
5. **History tab** — check results and checkpoints in `TrainResult/`
6. **Convert tab** — export a trained `.pth` to a TensorRT engine
7. **Dataset Convert tab** — turn AnyLabeling / LabelMe labels into a training-ready dataset

## Dataset Format

### Classification — PPLCNet / YOLO-Cls / EfficientNet

```
dataset/
├── train/
│   ├── cat/
│   └── dog/
└── val/
    ├── cat/
    └── dog/
```

`Gather2Classify.py` builds this layout from a raw `<root>/<class>/*.jpg` folder.

### Detection — YOLO

```
dataset/
├── train/
│   ├── images/
│   └── labels/       # <class> <x_c> <y_c> <w> <h>  (normalized 0-1)
├── val/
│   ├── images/
│   └── labels/
└── data.yaml
```

### Segmentation — YOLO

Same as detection, but label files use polygon points:
```
# <class> <x1> <y1> <x2> <y2> ... <xn> <yn>
```

### Detection / Segmentation — RF-DETR

**COCO format** (auto-detected):
```
dataset/
├── train/
│   ├── img001.jpg
│   └── _annotations.coco.json
└── val/
    ├── img002.jpg
    └── _annotations.coco.json
```

**YOLO format** — same structure as YOLO detection / segmentation above.

### Semantic Segmentation — DinoUperNet / DinoV3ConvNextUperNet / DinoV3PMT / HRNet / FlashInternImageMask2Former

```
dataset/
├── train/
│   ├── images/
│   └── masks/        # single-channel PNG, pixel value = class index (0 = background)
└── val/
    ├── images/
    └── masks/
```

Mask file names must match image file names.

### Anomaly Detection — DinomalyV2

MVTec-style folder for one item:
```
dataset/
├── train/
│   └── good/         # normal images only
├── test/
│   ├── good/
│   └── <defect>/
└── ground_truth/
    └── <defect>/     # defect masks
```

### Text Recognition — PPOCRv5ServerRec / PPOCRv5MobileRec

PPOCRLabel format; train / val split is done automatically (`ValRatio`):
```
dataset/
├── Label.txt         # <image path>\t[{"transcription": "...", "points": [[x,y], ...]}, ...]
├── fileState.txt     # optional — only samples with state 1 are used
└── images...
```

## Saving Configs

Configs are stored in `Configs/<ModelName>/` as YAML files. Use **Save** in the config toolbar to name and save the current configuration, **Delete** to remove it, and **Reset** to restore defaults.

## Scripts

Standalone scripts (edit the paths at the top of each file, then run with the venv Python):

| Folder / file | Purpose |
|---------------|---------|
| `Inference/` | Run trained models on an image, folder or video — EfficientNet, RF-DETR, DinoV3ConvNextUperNet, DinoV3PMT, FlashInternImageMask2Former; ConvNeXt feature visualization |
| `WeightConverter/` | Export weights: `.pth` → ONNX (DinoUperNet, DinoV3ConvNextMask2Former, EfficientNet, FlashInternImageMask2Former, RF-DETR), ONNX / torch → OpenVINO IR (DinoUperNet, EfficientNet), ONNX → TensorRT (DinoUperNet, DinoV3ConvNextMask2Former) |
| `DatasetConverter/` | AnyLabeling / LabelMe converters used by the Dataset Convert tab |
| `Gather2Classify.py` | Raw class folders → `train/` + `val/` classification dataset |
| `export_best_from_ckpt.py` | Export the best checkpoint of a finished run to `inference_model_best.{onnx,xml,bin}` without retraining |
| `installer.py` | Build a standalone `MemoTrainer.exe` (PyInstaller) and an offline Setup `.iso` (Inno Setup 6) |
| `tools/diag_train.py` | Headless short training run to compare the exe build with the venv |

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

### MIT License Permissions
- ✅ Commercial use
- ✅ Modification
- ✅ Distribution
- ✅ Private use

**Condition**: Include a copy of the license and copyright notice.
