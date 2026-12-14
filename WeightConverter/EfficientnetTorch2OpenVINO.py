"""
Convert EfficientNet .pth -> OpenVINO IR (.xml + .bin).

Pipeline:
  LoadWeight (+ PreprocessWrapper neu MixPreprocess)
  -> ov.convert_model(torch model, example_input)          (VIA_ONNX = False, mac dinh)
     hoac torch.onnx.export (dynamo, opset 20) -> ov.convert_model(onnx)
                                                            (VIA_ONNX = True, nhu memolib Export)
  -> ov.save_model

IN_CHANNELS = 1: input gray [1, 1, H, W] pixel 0..255 (khong normalize ngoai), graph tu
  lap 3 kenh + /255 + normalize ImageNet. IN_CHANNELS = 3: input RGB nhu memolib.

STATIC_SHAPE = True (mac dinh): input co dinh [1, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE].
  C# OpenvinoModel.LoadModel lay H/W tu infer_request.get_input_tensor().shape;
  voi model dynamic tensor do la [0, 3, 0, 0] (size 0) -> set_data ghi vao buffer
  rong -> AccessViolationException. False -> [-1, 3, -1, -1] (batch + H/W dynamic).

WRITE_CS_CLASSES: ghi Weights/classes.txt dang C# doc duoc ("Co Khong ":
  1 dong, split ' ', C# bo ky tu cuoi). memolib ghi moi class 1 dong -> C# doc ra ["C"].

Khac memolib Export o 3 diem:
  - ONNX trung gian ghi vao thu muc tam -> KHONG de len best.onnx/last.onnx
    cua EfficientnetTorch2Onnx.
  - COMPRESS_TO_FP16 chinh duoc. memolib dung default cua ov.save_model (FP16):
    voi last.pth cua AxuanCoKhong, FP16 lam logits lech ~3.4 so voi torch,
    FP32 chi lech ~1e-3.
  - Dummy batch = 2 de torch.export khong specialize batch ve 1.

- Quet WEIGHTS_DIR tim tat ca file .pth, auto-detect arch/num_classes tu checkpoint
  (dung chung _detect_arch cua EfficientnetTorch2Onnx).
- MIX_PREPROCESS phai khop config luc train:
    False -> input da normalize ImageNet (float)
    True  -> input [0, 255], graph tu /255 + normalize (PreprocessWrapper)
- VERIFY: so output torch vs OpenVINO tren input random.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import openvino as ov
import torch

from MemoLib.Model.Efficientnet import EfficientNet
from MemoLib.Model.BaseModel.eClassificationModel import eEfficientNetModel
from MemoLib.Model.BaseModel.PreprocessWrapper import PreprocessWrapper

sys.path.insert(0, str(Path(__file__).resolve().parent))
from EfficientnetTorch2Onnx import _detect_arch


# -- Config (khop Configs/EfficientNet/AxuanCoKhong.yaml) --
WEIGHTS_DIR      = r"D:\Nghia\Python-Workspace\MemoTrainer\TrainResult\AxuanCoKhong_20261208_203557\Weights"

# Fallback neu auto-detect that bai (e.g. V2 variants)
ARCHITECTURE     = eEfficientNetModel.V2M
NUM_CLASSES      = 2
IMAGE_SIZE       = 256
MIX_PREPROCESS   = False        # chi dung khi IN_CHANNELS=3 (gray luon normalize trong graph)
WEIGHT_GLOB      = "*.pth"

# 1: input gray [1, 1, H, W], pixel 0..255. Graph lap 1->3 kenh, /255, normalize ImageNet
#    (giong luc train: ImageFolder doc anh L -> RGB R=G=B -> Normalize tung kenh).
# 3: input color [1, 3, H, W] RGB, MIX_PREPROCESS quyet dinh normalize trong/ngoai graph.
IN_CHANNELS      = 3

# False (mac dinh): ov.convert_model truc tiep tu torch model (trace tren CPU, khong qua ONNX).
#   V2XL best.pth: ~20s, lech torch CPU 2.7e-07, top1 khop.
# True: torch.onnx.export(dynamo) -> ONNX -> OV nhu memolib Export. V2XL mat ~14.8h o buoc
#   torch.onnx.export (treo sau "Translate the graph into ONNX... ✅").
# STATIC_SHAPE=False luon di ONNX: trace co the dong cung padding theo H/W.
VIA_ONNX         = False

# Device torch dung de load weight + export ONNX (chi co tac dung khi di ONNX;
# duong truc tiep luon trace tren CPU):
#   "cpu" | "gpu" / "cuda" | "cuda:1" | "auto" (cuda neu co, nguoc lai cpu)
# Chon "gpu" ma khong co CUDA -> tu fallback ve cpu. VERIFY luon chay torch CPU.
DEVICE           = "gpu"

OPSET            = 20
STATIC_SHAPE     = True        # True: [1, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE] cho C# OpenvinoModel
COMPRESS_TO_FP16 = False        # True: .bin nho ~1/2 nhung co the lech nhieu (xem docstring)
WRITE_CS_CLASSES = True

VERIFY           = True
VERIFY_BATCH     = 2            # chi dung khi STATIC_SHAPE=False (check dynamic batch)


def _log(level: str, msg: str):
    print(f"[{level}] {msg}")


def _resolve_device(name: str) -> torch.device:
    name = name.strip().lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "gpu":
        name = "cuda"
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        _log("Warning", f"DEVICE='{name}' nhung CUDA khong kha dung -> dung CPU")
        return torch.device("cpu")
    return dev


class _GrayInput(torch.nn.Module):
    """[B, 1, H, W] pixel 0..255 -> lap 3 kenh -> /255 + normalize ImageNet -> model."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.inner = PreprocessWrapper(model)

    def forward(self, x):
        return self.inner(x.expand(-1, 3, -1, -1))


def _load_model(m: EfficientNet, pth_path: Path) -> torch.nn.Module:
    raw_sd = torch.load(pth_path, map_location="cpu", weights_only=True)
    arch, num_classes = _detect_arch(raw_sd)
    del raw_sd

    if arch is not None:
        m.cfg.Architecture = arch
        m.ClassesNumber    = num_classes
    else:
        _log("Warning", f"Cannot auto-detect arch from '{pth_path.name}' — "
                        f"using configured {m.cfg.Architecture.name}. "
                        f"For V2 variants set ARCHITECTURE manually.")
        if num_classes is not None:
            m.ClassesNumber = num_classes
    _log("Info", f"arch={m.cfg.Architecture.name} | num_classes={m.ClassesNumber}")

    model = m.LoadWeight(str(pth_path))
    if IN_CHANNELS == 1:
        model = _GrayInput(model)
    elif MIX_PREPROCESS:
        model = PreprocessWrapper(model)
    return model.to(m.Device).eval()


def _random_input(batch: int) -> np.ndarray:
    if IN_CHANNELS == 1 or MIX_PREPROCESS:
        return np.random.randint(0, 256, (batch, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)
    return np.random.randn(batch, 3, IMAGE_SIZE, IMAGE_SIZE).astype(np.float32)


def _export_ir(model: torch.nn.Module, device: torch.device, xml_path: Path):
    in_shape = [1, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE] if STATIC_SHAPE else [-1, IN_CHANNELS, -1, -1]
    if VIA_ONNX or not STATIC_SHAPE:
        _export_ir_onnx(model, device, xml_path, in_shape)
        how = "torch -> ONNX (dynamo) -> OV"
    else:
        _export_ir_direct(model, xml_path, in_shape)
        how = "torch -> OV"
    _log("Info", f"Exported OpenVINO ({how}): {xml_path} (shape={in_shape}, FP16={COMPRESS_TO_FP16})")


def _export_ir_direct(model: torch.nn.Module, xml_path: Path, in_shape: list):
    # OV PyTorch frontend trace tren CPU (model.cpu() in-place; verify cung chay CPU)
    example = torch.from_numpy(_random_input(1))
    with torch.no_grad():
        ov_model = ov.convert_model(model.cpu(), example_input=example,
                                    input=[ov.PartialShape(in_shape)])
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=COMPRESS_TO_FP16)
    del ov_model


def _export_ir_onnx(model: torch.nn.Module, device: torch.device, xml_path: Path, in_shape: list):
    dummy = torch.from_numpy(_random_input(2)).to(device)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        onnx_path = str(Path(tmp) / "model.onnx")
        with torch.no_grad():
            torch.onnx.export(
                model, dummy, onnx_path,
                input_names   = ["input"],
                output_names  = ["output"],
                dynamic_axes  = {
                    "input":  {0: "batch_size", 2: "height", 3: "width"},
                    "output": {0: "batch_size"},
                },
                opset_version = OPSET,
                dynamo        = True,
            )

        ov_model = ov.convert_model(onnx_path, input=[("input", ov.PartialShape(in_shape))])
        ov.save_model(ov_model, str(xml_path), compress_to_fp16=COMPRESS_TO_FP16)
        del ov_model    # release mmap on external .onnx.data before tmp cleanup


def _write_cs_classes(weights_dir: Path):
    src = weights_dir.parent / "classes.txt"
    if not src.exists():
        _log("Warning", f"Not found {src} — skip C# classes file")
        return
    lines = [l.strip() for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    names = lines[0].split() if len(lines) == 1 else lines
    if any(" " in n for n in names):
        _log("Warning", f"Class name co dau cach, C# split ' ' se sai: {names}")
    dst = weights_dir / "classes.txt"
    dst.write_text(" ".join(names) + " ", encoding="utf-8")
    _log("Info", f"Wrote C# classes: {dst} -> {names}")


def _verify(model: torch.nn.Module, xml_path: Path):
    # Reference chay torch CPU FP32: CUDA mac dinh conv TF32, tu no da lech ~1.0 tren last.pth
    x = _random_input(1 if STATIC_SHAPE else VERIFY_BATCH)
    with torch.no_grad():
        ref = model.cpu()(torch.from_numpy(x)).float().numpy()

    compiled = ov.Core().compile_model(str(xml_path), "CPU")
    out = compiled(x)[compiled.output(0)]

    max_diff  = float(np.abs(ref - out).max())
    same_top1 = bool((ref.argmax(1) == out.argmax(1)).all())
    level     = "Info" if same_top1 and max_diff < 1e-2 else "Warning"
    _log(level, f"Verify: out shape={tuple(out.shape)} | max|diff|={max_diff:.2e} | top1 match={same_top1}")


def _convert_one(m: EfficientNet, pth_path: Path) -> Path:
    xml_path = pth_path.with_suffix(".xml")
    model = _load_model(m, pth_path)
    try:
        _export_ir(model, m.Device, xml_path)
        if VERIFY:
            _verify(model, xml_path)
    finally:
        model.cpu()
        del model
        torch.cuda.empty_cache()
    return xml_path


def main():
    weights_dir = Path(WEIGHTS_DIR)
    if not weights_dir.is_dir():
        raise FileNotFoundError(f"Weights dir not found: {weights_dir}")

    pths = sorted(weights_dir.glob(WEIGHT_GLOB))
    if not pths:
        print(f"No {WEIGHT_GLOB} in {weights_dir}")
        return

    m = EfficientNet()
    m.cfg.Architecture    = ARCHITECTURE
    m.cfg.IsUsePretrained = False
    m.ClassesNumber       = NUM_CLASSES
    m.callbacks           = _log
    m.Device              = _resolve_device(DEVICE)    # LoadWeight dung m.Device cho map_location + .to()

    print(f"OpenVINO: {ov.__version__}")
    print(f"Found {len(pths)} weight file(s) | device={m.Device} | image_size={IMAGE_SIZE} | "
          f"static={STATIC_SHAPE} | mix_preprocess={MIX_PREPROCESS} | fp16={COMPRESS_TO_FP16}")

    if WRITE_CS_CLASSES:
        _write_cs_classes(weights_dir)

    n_ok = n_fail = 0
    for pth in pths:
        print(f"\n>> Converting: {pth}")
        try:
            _convert_one(m, pth)
            n_ok += 1
        except Exception as ex:
            n_fail += 1
            print(f"[FAIL] {pth.name}: {ex}")

    print(f"\nDone. ok={n_ok} | fail={n_fail} | dir={weights_dir}")


if __name__ == "__main__":
    main()
