"""
Convert LabelMe / AnyLabeling dataset → Ultralytics YOLO detection format.

Images without a matching JSON are treated as background samples
(an empty .txt label file is produced). This lets YOLO learn negatives.

Source layout:
    Dataset/
        <name>.bmp  (or .jpg / .png / .tif)
        <name>.json  (LabelMe, shape_type = rectangle or polygon)

Output layout (Ultralytics-standard, consumed by memolib Yolo):
    ConvertedDataset/
        data.yaml
        train/
            images/   *.png
            labels/   *.txt   (class_id cx cy w h  — normalized; empty = background)
        valid/
            images/
            labels/

Usage:
    python Anylabeling2Yolo.py
    python Anylabeling2Yolo.py --src Dataset --dst Out --val-ratio 0.1 --classes NG
"""

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


IMG_EXTS = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")


# ── class discovery ───────────────────────────────────────────────────────────

def build_label2id(
    json_files: list[Path],
    ignore: set[str],
    classes: list[str] | None,
) -> dict[str, int]:
    """If `classes` is provided, use it verbatim (order = id). Otherwise scan JSONs."""
    if classes:
        return {name: idx for idx, name in enumerate(classes) if name not in ignore}

    labels: set[str] = set()
    for jpath in json_files:
        with open(jpath, encoding="utf-8") as f:
            ann = json.load(f)
        for shape in ann.get("shapes", []):
            lbl = shape["label"]
            if lbl not in ignore:
                labels.add(lbl)
    return {name: idx for idx, name in enumerate(sorted(labels))}


# ── per-JSON conversion ───────────────────────────────────────────────────────

def convert_json(
    json_path: Path,
    label2id: dict[str, int],
    ignore: set[str],
) -> list[str]:
    with open(json_path, encoding="utf-8") as f:
        ann = json.load(f)

    h, w = ann["imageHeight"], ann["imageWidth"]
    lines: list[str] = []

    for shape in ann.get("shapes", []):
        label = shape["label"]
        if label in ignore or label not in label2id:
            continue
        class_id = label2id[label]
        pts = np.array(shape["points"], dtype=np.float32)
        shape_type = shape.get("shape_type")

        if shape_type == "rectangle":
            x_min, y_min = pts.min(axis=0)
            x_max, y_max = pts.max(axis=0)
        elif shape_type == "polygon":
            x_min, y_min = pts.min(axis=0)
            x_max, y_max = pts.max(axis=0)
        else:
            continue

        cx = ((x_min + x_max) / 2) / w
        cy = ((y_min + y_max) / 2) / h
        bw = (x_max - x_min) / w
        bh = (y_max - y_min) / h
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    return lines


# ── data.yaml ─────────────────────────────────────────────────────────────────

def write_yaml(dst: Path, label2id: dict[str, int]) -> None:
    names = [name for name, _ in sorted(label2id.items(), key=lambda x: x[1])]
    lines = [
        f"path: {dst.resolve()}",
        f"train: train/images",
        f"val: valid/images",
        f"nc: {len(names)}",
        f"names: {names}",
    ]
    (dst / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ── main ──────────────────────────────────────────────────────────────────────

def run(
    src: str | Path,
    dst: str | Path,
    ignore: list[str] | None = None,
    classes: list[str] | None = None,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict:
    """Convert a LabelMe dataset → Ultralytics YOLO detection dataset.

    - Images with a matching .json → bbox lines (polygons → bounding box).
    - Images without a .json       → empty .txt (treated as background by YOLO).
    """
    src    = Path(src)
    dst    = Path(dst)
    ignore = set(ignore or [])
    random.seed(seed)

    # Collect ALL images (not just the ones with JSON).
    all_images = sorted([p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS])
    if not all_images:
        raise FileNotFoundError(f"No images found in {src}")

    json_files = sorted(src.glob("*.json"))
    labeled_stems = {jp.stem for jp in json_files}
    background_images = [p for p in all_images if p.stem not in labeled_stems]

    print(f"Found {len(all_images)} images  "
          f"({len(all_images) - len(background_images)} labeled, "
          f"{len(background_images)} background) in {src}")

    # Default: single class "NG" if nothing provided and no auto-discovery wanted.
    if classes is None and not json_files:
        classes = ["NG"]
    label2id = build_label2id(json_files, ignore, classes)
    if not label2id:
        raise ValueError("No classes found (empty JSONs and no --classes provided).")

    print(f"\nClasses ({len(label2id)}):")
    for name, cid in sorted(label2id.items(), key=lambda x: x[1]):
        print(f"  {cid}  {name}")
    if ignore:
        print(f"Ignored: {', '.join(sorted(ignore))}")

    for split in ("train", "valid"):
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        (dst / split / "labels").mkdir(parents=True, exist_ok=True)

    write_yaml(dst, label2id)
    print(f"\ndata.yaml -> {dst / 'data.yaml'}")

    indices = list(range(len(all_images)))
    random.shuffle(indices)
    n_val   = max(1, int(len(indices) * val_ratio)) if val_ratio > 0 else 0
    val_idx = set(indices[:n_val])

    counts   = {"train": 0, "valid": 0}
    bg_count = {"train": 0, "valid": 0}
    errors: list[tuple[str, str]] = []

    for i, img_path in enumerate(tqdm(all_images, desc="Converting")):
        split    = "valid" if i in val_idx else "train"
        out_stem = img_path.stem
        json_path = img_path.with_suffix(".json")

        try:
            if json_path.exists():
                lines = convert_json(json_path, label2id, ignore)
            else:
                lines = []  # background sample
        except Exception as e:
            errors.append((img_path.name, str(e)))
            continue

        # Normalize to .png (consistent with the other converters in this project).
        out_img = dst / split / "images" / f"{out_stem}.png"
        if img_path.suffix.lower() == ".png":
            shutil.copy2(img_path, out_img)
        else:
            Image.open(img_path).convert("RGB").save(out_img)

        label_content = "\n".join(lines) + "\n" if lines else ""
        (dst / split / "labels" / f"{out_stem}.txt").write_text(
            label_content, encoding="utf-8"
        )
        counts[split] += 1
        if not lines:
            bg_count[split] += 1

    print(f"\nDone.")
    print(f"  train : {counts['train']} samples  ({bg_count['train']} background)")
    print(f"  valid : {counts['valid']} samples  ({bg_count['valid']} background)")
    print(f"  output: {dst.resolve()}")

    if errors:
        print(f"\n[WARN] {len(errors)} file(s) failed:")
        for name, msg in errors:
            print(f"  {name}: {msg}")

    return {
        "train": counts["train"],
        "valid": counts["valid"],
        "background_train": bg_count["train"],
        "background_valid": bg_count["valid"],
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert LabelMe → Ultralytics YOLO detection dataset "
                    "(images without JSON become background samples)."
    )
    parser.add_argument("--src", default=r"E:\TempData\HuyntBonding\train")
    parser.add_argument("--dst", default=r"E:\TempData\HuyntBonding\train_YOLO")
    parser.add_argument("--ignore",    nargs="*", default=[])
    parser.add_argument("--classes",   nargs="*", default=["NG"],
                        help="Ordered class list; order defines class_id. "
                             "Pass empty to auto-discover from JSONs.")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed",      type=int,   default=42)
    args = parser.parse_args()
    classes = args.classes if args.classes else None
    run(args.src, args.dst, args.ignore, classes, args.val_ratio, args.seed)


if __name__ == "__main__":
    main()
