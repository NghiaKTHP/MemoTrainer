"""
Convert RFDETR Lightning checkpoint (.ckpt) -> ONNX.

Load a PyTorch-Lightning .ckpt produced by RFDETRModel training, copy weights
into a fresh rfdetr model (with matching arch / resolution; num_classes is
read from the checkpoint's class_embed),
then call rfdetr's built-in `.export()` to emit `inference_model.onnx` next
to the checkpoint.

DYNAMIC_BATCH = True -> input/outputs co dim0 = "batch" (H/W van FIX bang
IMAGE_SIZE). Dummy batch = 2 khi trace de tracer khong bake batch=1 thanh
hang so.
"""

import sys
from pathlib import Path

import torch

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


# ── Allow importing memolib ───────────────────────────────────────────────
MEMOLIB_ROOT = r"D:\Nghia\Python-Workspace\MemoLibV2"
if MEMOLIB_ROOT not in sys.path:
    sys.path.insert(0, MEMOLIB_ROOT)

from rfdetr import (
    RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge,
    RFDETRSegNano, RFDETRSegSmall, RFDETRSegMedium, RFDETRSegLarge,
)


# ── Config ────────────────────────────────────────────────────────────────
CKPT_PATH    = r"D:\Nghia\Python-Workspace\MemoTrainer\TrainResult\WooriTech_20260717_105046\last - Copy.ckpt"
ARCH         = "RFDETRNano"   # RFDETRNano | RFDETRSmall | RFDETRMedium | RFDETRLarge
TASK         = "detect"       # detect | segment
IMAGE_SIZE   = 512            # phải chia hết cho 32
OUTPUT_DIR   = None           # None -> cùng folder với .ckpt

# Dynamic batch export config (H/W FIXED, chi batch dynamic)
DYNAMIC_BATCH = True
VERIFY_BATCHES = (1, 2, 4)    # batch sizes de sanity-check bang ONNXRuntime


_DET_MAP = {
    "RFDETRNano":   RFDETRNano,
    "RFDETRSmall":  RFDETRSmall,
    "RFDETRMedium": RFDETRMedium,
    "RFDETRLarge":  RFDETRLarge,
}
_SEG_MAP = {
    "RFDETRNano":   RFDETRSegNano,
    "RFDETRSmall":  RFDETRSegSmall,
    "RFDETRMedium": RFDETRSegMedium,
    "RFDETRLarge":  RFDETRSegLarge,
}


def _strip_prefix(state_dict: dict, prefix: str = "model.") -> dict:
    out = {}
    for k, v in state_dict.items():
        out[k[len(prefix):] if k.startswith(prefix) else k] = v
    return out


def _verify(model, onnx_path: Path, image_size: int, batches) -> None:
    """Sanity-check ONNX bang ONNXRuntime (CPU).

    1) Dynamic batch: output batch=N phai trung voi chay tung anh batch=1.
    2) ONNX vs PyTorch: input random -> top-k query selection co the dao thu tu
       vai query do sai so float (~1e-5), nen chi bao so query lech, khong fail.
    """
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        print("[WARN] onnxruntime not installed -> skip verify")
        return

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    print(f"ONNX input shape: {sess.get_inputs()[0].shape}")

    inner = model.model.model.cpu().eval()
    key_map = {"dets": "pred_boxes", "labels": "pred_logits", "masks": "pred_masks"}
    for b in batches:
        x = torch.rand(b, 3, image_size, image_size)
        outs = sess.run(out_names, {in_name: x.numpy()})

        singles = [sess.run(out_names, {in_name: x[i:i + 1].numpy()}) for i in range(b)]
        batch_diff = max(float(np.abs(out[i] - singles[i][k][0]).max())
                         for k, out in enumerate(outs) for i in range(b))
        if batch_diff > 1e-4:
            raise RuntimeError(f"batch={b}: output khác khi chạy từng ảnh (max|diff|={batch_diff:.2e})"
                               " -> batch bị bake static trong graph")

        with torch.no_grad():
            ref = inner(x)
        for name, out in zip(out_names, outs):
            r = ref[key_map[name]].numpy()
            if r.shape != out.shape:
                raise RuntimeError(f"batch={b} '{name}' shape mismatch: torch {r.shape} vs onnx {out.shape}")
        boxes = outs[out_names.index("dets")]
        n_off = int((np.abs(ref["pred_boxes"].numpy() - boxes).max(-1) > 1e-3).sum())
        print(f"  batch={b}: OK (batch-consistent, max|diff|={batch_diff:.1e}),"
              f" vs PyTorch: {n_off}/{boxes.shape[0] * boxes.shape[1]} query lệch")


def convert(ckpt_path: str, arch: str, task: str,
            image_size: int, output_dir: str | None = None,
            dynamic_batch: bool = True) -> str:
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if image_size % 32 != 0:
        new_size = ((image_size + 31) // 32) * 32
        print(f"[WARN] image_size={image_size} không chia hết cho 32 -> {new_size}")
        image_size = new_size

    cls_map = _SEG_MAP if task == "segment" else _DET_MAP
    if arch not in cls_map:
        raise ValueError(f"Unknown arch '{arch}'. Expected {list(cls_map)}")

    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)

    # Lightning prefixes inner LWDETR keys with "model."
    raw_state = _strip_prefix(state_dict, prefix="model.")

    # class_embed có num_classes + 1 (background) output -> đọc num_classes từ ckpt
    ce_weight = raw_state.get("class_embed.weight")
    if ce_weight is None:
        raise KeyError("Không tìm thấy 'class_embed.weight' trong checkpoint -> không đọc được num_classes")
    num_classes = ce_weight.shape[0] - 1

    print(f"Building {arch} (task={task}, num_classes={num_classes}, resolution={image_size})")
    model = cls_map[arch](
        pretrain_weights=None,
        num_classes=num_classes,
        resolution=image_size,
    )

    inner = model.model.model  # RFDETR -> ModelContext -> LWDETR
    missing, unexpected = inner.load_state_dict(raw_state, strict=False)
    if missing:
        print(f"[WARN] {len(missing)} missing keys (first 5): {missing[:5]}")
    if unexpected:
        print(f"[WARN] {len(unexpected)} unexpected keys (first 5): {unexpected[:5]}")
    if not missing and not unexpected:
        print("Weights loaded (strict match).")

    out_dir = Path(output_dir) if output_dir else ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Exporting ONNX -> {out_dir} (dynamic_batch={dynamic_batch})")
    model.export(
        output_dir=str(out_dir),
        shape=(image_size, image_size),
        # Dummy batch = 2 khi dynamic -> tracer track dim0 la variable.
        batch_size=2 if dynamic_batch else 1,
        dynamic_batch=dynamic_batch,
        verbose=False,
    )

    final = out_dir / f"{ckpt_path.stem}.onnx"
    candidates = [p for p in out_dir.glob("*.onnx") if p != final]
    if not candidates:
        raise FileNotFoundError(f"ONNX file not produced in {out_dir}")
    produced = max(candidates, key=lambda p: p.stat().st_mtime)
    if final.exists():
        final.unlink()
    produced.rename(final)

    print("Verifying ONNX vs PyTorch...")
    _verify(model, final, image_size, VERIFY_BATCHES if dynamic_batch else (1,))

    print(f"Done: {final}")
    return str(final)


def main():
    convert(CKPT_PATH, ARCH, TASK, IMAGE_SIZE, OUTPUT_DIR, DYNAMIC_BATCH)


if __name__ == "__main__":
    main()
