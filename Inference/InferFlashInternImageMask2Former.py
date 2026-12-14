"""
FlashInternImage-Mask2Former inference script (semantic segmentation).

Loads a trained FlashInternImage-Mask2Former checkpoint (.pth) via memolib and
runs prediction on an image, folder of images, or video. Saves annotated
overlays and optionally raw class-index mask PNGs + JSON summary.

The Mask2Former head is a mask-classification decoder; we rely on the built-in
Predict() so preprocessing matches training exactly (BGR->RGB, ImageNet
normalize, resize to ImageSize, forward, argmax, upsample to original HxW).

Usage:
    python InferFlashInternImageMask2Former.py ^
        --weights TrainResult\\LG_PCBV5_DIEP_20260917_200913\\Weights\\best.pth ^
        --source  D:\\images ^
        --out     D:\\images_out ^
        --arch    FLASH_T ^
        --image-size 640

Architectures: FLASH_T | FLASH_S | FLASH_B | FLASH_L
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from MemoLib.Model.FlashInternImageMask2Former.FlashInternImageMask2Former import (
    FlashInternImageMask2Former,
)
from MemoLib.Model.BaseModel.eSegmentationModel import eFlashInternImageMask2FormerModel


_ARCH_MAP = {
    "FLASH_T": eFlashInternImageMask2FormerModel.FLASH_T,
    "FLASH_S": eFlashInternImageMask2FormerModel.FLASH_S,
    "FLASH_B": eFlashInternImageMask2FormerModel.FLASH_B,
    "FLASH_L": eFlashInternImageMask2FormerModel.FLASH_L,
}

_IMG_EXTS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
_VID_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def _default_meta_weights_dir() -> Path:
    # Project root = parent of Inference/. FlashInternImage's LoadWeight tự
    # resolve <base>/Weights/FlashInternImage theo sys.argv[0]; khi chạy từ
    # Inference/ base đó trỏ sai nên resolve về root project.
    return Path(__file__).resolve().parent.parent / "Weights" / "FlashInternImage"


def load_model(weights: str, arch: str, num_classes: int, image_size: int,
               num_queries: int, transformer_decoder_layers: int,
               pixel_decoder_encoder_layers: int, decode_feat_channels: int,
               num_heads: int, num_feature_levels: int,
               meta_weights_dir: str | None,
               device: str | None) -> FlashInternImageMask2Former:
    if arch not in _ARCH_MAP:
        raise ValueError(f"Unknown architecture '{arch}'. Expected one of {list(_ARCH_MAP)}")

    inst = FlashInternImageMask2Former()
    # LoadWeight build model từ cfg, không đọc sidecar .json như PMT — phải
    # set đủ tham số khớp training trước khi gọi, nếu không decode head sẽ
    # build sai → load_state_dict skip key → mask rác.
    inst.cfg.Architecture              = _ARCH_MAP[arch]
    inst.cfg.ImageSize                 = image_size
    inst.cfg.NumQueries                = num_queries
    inst.cfg.TransformerDecoderLayers  = transformer_decoder_layers
    inst.cfg.PixelDecoderEncoderLayers = pixel_decoder_encoder_layers
    inst.cfg.DecodeFeatChannels        = decode_feat_channels
    inst.cfg.NumHeads                  = num_heads
    inst.cfg.NumFeatureLevels          = num_feature_levels
    inst.ClassesNumber                 = num_classes

    meta_dir = Path(meta_weights_dir) if meta_weights_dir else _default_meta_weights_dir()
    inst.cfg.MetaWeightsDir = str(meta_dir.resolve())

    if device:
        inst.Device = torch.device(device)

    if not Path(weights).exists():
        raise FileNotFoundError(f"Weights file không tồn tại: {weights}")

    # LoadWeight tự load checkpoint (full-model hoặc backbone-only, có remap
    # mmseg 0.27 -> 1.2) và .to(Device).
    inst.LoadWeight(weights)
    inst.model.eval()
    return inst


def _color(idx: int) -> tuple[int, int, int]:
    if idx == 0:
        return (0, 0, 0)
    rng = np.random.default_rng(idx * 9973 + 1)
    return tuple(int(c) for c in rng.integers(60, 255, size=3))


def _build_palette(num_classes: int) -> np.ndarray:
    return np.array([_color(i) for i in range(num_classes)], dtype=np.uint8)


@torch.no_grad()
def _predict_mask(model_inst: FlashInternImageMask2Former,
                  img_bgr: np.ndarray) -> np.ndarray:
    # Predict() nhận ảnh BGR (cv2), tự flip sang RGB bên trong, normalize
    # ImageNet, resize về ImageSize (cfg đã set khớp training), forward,
    # argmax rồi upsample về HxW gốc. Trả về int32 mask; cast về uint8 để
    # khớp convention lưu PNG (class-index 0..N-1 nằm gọn trong uint8).
    return model_inst.Predict(img_bgr).astype(np.uint8)


def _draw(img_bgr: np.ndarray, mask: np.ndarray, palette: np.ndarray,
          class_names: list[str] | None, alpha: float) -> np.ndarray:
    color_mask = palette[mask]                         # HxWx3 RGB
    color_mask = cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR)
    fg = mask > 0
    out = img_bgr.copy()
    if fg.any():
        blended = cv2.addWeighted(img_bgr, 1.0 - alpha, color_mask, alpha, 0)
        out[fg] = blended[fg]

    classes_present = sorted(int(c) for c in np.unique(mask) if c > 0)
    if not classes_present:
        return out

    y = 8
    for cid in classes_present:
        name = class_names[cid] if (class_names and cid < len(class_names)) else f"id{cid}"
        line = f"{name} ({cid})"
        (tw, th), bl = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        color_bgr = tuple(int(c) for c in cv2.cvtColor(
            palette[cid].reshape(1, 1, 3), cv2.COLOR_RGB2BGR).ravel())
        cv2.rectangle(out, (0, y), (tw + 24, y + th + bl + 4), color_bgr, -1)
        cv2.rectangle(out, (4, y + 3), (16, y + th + bl - 1), color_bgr, -1)
        cv2.putText(out, line, (20, y + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        y += th + bl + 8
    return out


def _mask_stats(mask: np.ndarray, class_names: list[str] | None) -> list[dict]:
    ids, counts = np.unique(mask, return_counts=True)
    total = int(mask.size)
    stats = []
    for cid, cnt in zip(ids.tolist(), counts.tolist()):
        cid = int(cid)
        stats.append({
            "class_id":   cid,
            "class_name": class_names[cid] if (class_names and cid < len(class_names)) else None,
            "pixels":     int(cnt),
            "ratio":      float(cnt) / total,
        })
    stats.sort(key=lambda x: -x["pixels"])
    return stats


def _collect_inputs(source: Path) -> tuple[list[Path], list[Path]]:
    if source.is_file():
        ext = source.suffix.lower()
        if ext in _IMG_EXTS: return [source], []
        if ext in _VID_EXTS: return [], [source]
        raise ValueError(f"Unsupported file extension: {ext}")
    if source.is_dir():
        imgs = sorted([p for p in source.rglob("*") if p.suffix.lower() in _IMG_EXTS])
        vids = sorted([p for p in source.rglob("*") if p.suffix.lower() in _VID_EXTS])
        return imgs, vids
    raise FileNotFoundError(f"Source not found: {source}")


def infer_image(model_inst, img_path: Path, out_dir: Path,
                palette: np.ndarray, class_names: list[str] | None,
                alpha: float, save_mask: bool, dump_json: bool) -> dict:
    pil     = Image.open(img_path).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    mask  = _predict_mask(model_inst, img_bgr)
    drawn = _draw(img_bgr, mask, palette, class_names, alpha)

    out_img = out_dir / f"{img_path.stem}.png"
    cv2.imwrite(str(out_img), drawn)

    result = {"image": str(img_path), "output": str(out_img),
              "classes": _mask_stats(mask, class_names)}

    if save_mask:
        mask_path = out_dir / f"{img_path.stem}_mask.png"
        cv2.imwrite(str(mask_path), mask)
        result["mask"] = str(mask_path)

    if dump_json:
        (out_dir / f"{img_path.stem}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8")
    return result


def infer_video(model_inst, vid_path: Path, out_dir: Path,
                palette: np.ndarray, class_names: list[str] | None,
                alpha: float) -> None:
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vid_path}")
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_dir / f"{vid_path.stem}.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            mask = _predict_mask(model_inst, frame)
            writer.write(_draw(frame, mask, palette, class_names, alpha))
    finally:
        cap.release()
        writer.release()


def _load_class_names(classes_file: str | None) -> list[str] | None:
    if not classes_file:
        return None
    p = Path(classes_file)
    if not p.exists():
        raise FileNotFoundError(f"classes file not found: {p}")
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run(weights: str, source: str, out: str, arch: str = "FLASH_T",
        image_size: int = 640,
        num_queries: int = 100,
        transformer_decoder_layers: int = 9,
        pixel_decoder_encoder_layers: int = 6,
        decode_feat_channels: int = 256,
        num_heads: int = 8,
        num_feature_levels: int = 3,
        meta_weights_dir: str | None = None,
        classes_file: str | None = None,
        class_names: list[str] | None = None,
        num_classes: int | None = None,
        alpha: float = 0.5,
        save_mask: bool = False,
        dump_json: bool = False,
        device: str | None = None) -> dict:
    out_dir = Path(out); out_dir.mkdir(parents=True, exist_ok=True)

    if class_names is None:
        class_names = _load_class_names(classes_file)

    if num_classes is None:
        if not class_names:
            raise ValueError("Cần --classes / --class-names hoặc --num-classes "
                             "để biết số class của model.")
        num_classes = len(class_names)

    palette = _build_palette(num_classes)

    model_inst = load_model(weights, arch, num_classes, image_size,
                            num_queries, transformer_decoder_layers,
                            pixel_decoder_encoder_layers, decode_feat_channels,
                            num_heads, num_feature_levels, meta_weights_dir, device)
    print(f"Loaded {arch} | ImageSize={image_size} | Classes={num_classes} "
          f"| Queries={num_queries} | DecoderLayers={transformer_decoder_layers} "
          f"| PixelDecLayers={pixel_decoder_encoder_layers} "
          f"| DecodeCh={decode_feat_channels} | Heads={num_heads} "
          f"| Levels={num_feature_levels} | Device={model_inst.Device}")

    images, videos = _collect_inputs(Path(source))
    print(f"Found {len(images)} image(s), {len(videos)} video(s) in {source}")

    summary: list[dict] = []
    for p in images:
        summary.append(infer_image(model_inst, p, out_dir, palette,
                                   class_names, alpha, save_mask, dump_json))
    for p in videos:
        infer_video(model_inst, p, out_dir, palette, class_names, alpha)

    if dump_json and summary:
        (out_dir / "predictions.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Done. Output -> {out_dir.resolve()}")
    return {"images": len(images), "videos": len(videos), "out": str(out_dir.resolve())}


def main() -> None:
    p = argparse.ArgumentParser(description="FlashInternImage-Mask2Former inference")
    p.add_argument("--weights",
                   default=r"E:\TempData\TapeInspection\TestSegment\last.pth",
                   help="Path to .pth checkpoint")
    p.add_argument("--source",      default=r"E:\TempData\TapeInspection\TestSegment\Pos1_0",
                   help="Image / folder / video path")
    p.add_argument("--out",         default=r"E:\TempData\TapeInspection\TestSegment\Pos1_0_out")
    p.add_argument("--arch",        default="FLASH_T",
                   choices=list(_ARCH_MAP.keys()))
    p.add_argument("--image-size",  type=int, default=224,
                   help="Input resolution (must match training; multiple of 32)")
    p.add_argument("--num-queries", type=int, default=100,
                   help="Mask2Former decoder queries (must match training)")
    p.add_argument("--transformer-decoder-layers", type=int, default=9,
                   help="Transformer decoder layers (must match training)")
    p.add_argument("--pixel-decoder-encoder-layers", type=int, default=6,
                   help="Pixel decoder encoder layers (must match training)")
    p.add_argument("--decode-feat-channels", type=int, default=256,
                   help="Pixel decoder feature channels (must match training)")
    p.add_argument("--num-heads", type=int, default=8,
                   help="Attention heads in Mask2Former (must match training)")
    p.add_argument("--num-feature-levels", type=int, default=3,
                   help="MSDeformAttn feature levels (must match training)")
    p.add_argument("--meta-weights-dir", default=None,
                   help="Folder chứa FlashInternImage pretrained .pth. Mặc định: "
                        "<project_root>/Weights/FlashInternImage.")
    p.add_argument("--classes",     default=None,
                   help="Path to classes.txt (one class per line)")
    p.add_argument("--class-names", nargs="*", default=["Background", "Copper", "Tin"],
                   help="Inline class name list (overrides --classes)")
    p.add_argument("--num-classes", type=int, default=3,
                   help="Override number of classes (fallback if no class names given)")
    p.add_argument("--alpha",       type=float, default=0.5,
                   help="Mask overlay opacity [0..1]")
    p.add_argument("--save-mask",   action="store_true",
                   help="Also save raw class-index PNG mask")
    p.add_argument("--json",        action="store_true",
                   help="Dump per-image + summary JSON")
    p.add_argument("--device",      default=None, help="cuda | cpu (auto if omitted)")
    args = p.parse_args()

    run(args.weights, args.source, args.out, args.arch, args.image_size,
        args.num_queries, args.transformer_decoder_layers,
        args.pixel_decoder_encoder_layers, args.decode_feat_channels,
        args.num_heads, args.num_feature_levels, args.meta_weights_dir,
        args.classes, args.class_names, args.num_classes,
        args.alpha, args.save_mask, args.json, args.device)


if __name__ == "__main__":
    main()
