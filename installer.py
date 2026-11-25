r"""Build MemoTrainer.exe with EVERY library from venv bundled (PyInstaller onedir).

What it does compared to build.py:
  * Force-collects every package installed in venv (collect_all), including the
    mmcv / mmdet / mmseg / DCNv4 CUDA ops and every MemoLib.* model that the app
    loads through importlib, so the exe runs DinoV3PMT, FlashInternImageMask2Former, ...
    on a machine without Python.
  * Flat layout (contents_directory='.'): Configs/, Weights/, TrainResult/, Logs/ sit
    next to MemoTrainer.exe. That matches both MemoLib's weight lookup (folder of
    sys.executable) and the cwd-relative paths used by the app.
  * Copies Configs/, Weights/, *.pt and the cached torch.hub repos (dinov3/dinov2)
    into the output so the target machine can run offline.
  * Runs `MemoTrainer.exe --selfcheck` after the build (imports every model, runs the
    mmcv + DCNv4 CUDA kernels, builds a FlashInternImage) and prints the report.
  * Packs everything into an offline Setup wizard with Inno Setup 6 (like the CUDA
    installer): choose folder, pick which pretrained weights to install, Start-menu /
    desktop shortcuts, uninstaller in "Apps & features".
  * Delivers it as ONE file: MemoTrainer-Setup-<ver>.iso. Windows refuses to run any
    .exe larger than 4 GB, so Inno Setup writes a small Setup .exe + a .bin with the
    data; both go into a UDF disc image (built with Windows' own IMAPI2, no extra tool).
    Double-clicking the .iso mounts it like a DVD -> run the Setup .exe on it.

Usage (from the project root):
    venv\Scripts\python.exe installer.py                    # build exe + Setup .iso
    venv\Scripts\python.exe installer.py --no-weights       # no Weights/ (~8.5 GB) in exe folder / Setup
    venv\Scripts\python.exe installer.py --hub-checkpoints  # also bundle torch hub checkpoints/
    venv\Scripts\python.exe installer.py --no-setup         # build the exe folder only
    venv\Scripts\python.exe installer.py --setup-only       # re-pack Setup from the last exe build
    venv\Scripts\python.exe installer.py --verify-setup     # + mount .iso, silent install / selfcheck / uninstall
    venv\Scripts\python.exe installer.py --no-iso           # Setup .exe + .bin files instead of one .iso
    venv\Scripts\python.exe installer.py --check-only       # only re-run selfcheck on the last build

Output:
    dist\installer\MemoTrainer\                 portable app folder (what the Setup installs)
    dist\installer\MemoTrainer-Setup-<ver>.iso  the offline installer, a single file
On the target machine:  double-click the .iso -> run MemoTrainer-Setup-<ver>.exe on the new drive
                        MemoTrainer.exe --selfcheck   -> selfcheck.log next to the exe + summary popup
                          (driver, every model import, mmcv / DCNv4 CUDA kernels vs PyTorch reference)
                        MemoTrainer.exe --run-script tools\diag_train.py --config Configs\...\X.yaml
                          -> headless 2-epoch training inside the bundle, log in tools\diag_train.log
Building the Setup needs Inno Setup 6 on the build machine:  winget install JRSoftware.InnoSetup
"""
import argparse
import datetime
import fnmatch
import importlib.metadata as md
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

APP_NAME = "MemoTrainer"
ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / "venv"
VENV_PY = VENV_DIR / "Scripts" / "python.exe"
WORK_DIR = ROOT / "build" / "installer"
DIST_DIR = ROOT / "dist" / "installer"
OUT_DIR = DIST_DIR / APP_NAME

# Distributions that are build/dev tooling only - not force-collected. If app code
# imports one of them statically, PyInstaller still picks it up through analysis.
SKIP_DISTS = {
    "pip", "setuptools", "wheel",
    "pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "pefile", "pywin32-ctypes",
    "pywin32", "git-filter-repo",
    "openmim", "openxlab", "opendatalab",  # `mim` installer CLI + its downloader
}
# Top-level import names never force-collected:
#   PyQt6 -> PyInstaller's Qt hooks bundle only the Qt modules the app really uses.
SKIP_NAMES = {"PyQt6", "tests", "test", "yapftests", "cpython"}
# Imported lazily / by string somewhere at runtime.
EXTRA_HIDDEN = ["pkg_resources", "PyQt6.sip", "yaml"]
# Compile-time only files dragged in by collect_all - never used at runtime.
# torch alone ships ~2.7 GB of static .lib files (dnnl.lib = 2.2 GB).
DATA_EXCLUDES = ["**/*.lib", "**/*.h", "**/*.hpp", "**/*.cuh", "**/*.pdb"]
# Packages that must run from real .py files on disk instead of the PYZ archive.
#   transformers: auto_docstring.get_model_name() does path.split(os.sep)[-3] on the
#   source path; inside PYZ that path is relative ("transformers\modeling_utils.py")
#   -> IndexError while importing any model (Mask2Former loss used by DinoV3PMT,
#   mmengine's Adafactor registration used by FlashInternImage).
COLLECTION_MODE = {"transformers": "py"}
# Project-local packages (main.py imports them; listed so nothing is missed).
LOCAL_PACKAGES = ["app", "DatasetConverter"]
# Stdlib parts not worth bundling. Everything else in the stdlib is bundled so code
# loaded at runtime from outside the exe (torch.hub repos) finds what it imports.
STDLIB_SKIP = {"test", "idlelib", "turtledemo", "ensurepip", "lib2to3", "venv",
               "distutils", "antigravity", "this", "pydoc_data"}

DATA_DIRS = ["Configs", "tools"]  # always copied next to the exe (tools/: scripts for --run-script)
WEIGHTS_DIR = "Weights"           # copied unless --no-weights

# ── Setup (Inno Setup) ───────────────────────────────────────────────────────
STAGE_DIR = WORK_DIR / "setup"                 # Inno Setup output (.exe + .bin) before it goes into the .iso
SETUP_DIR = DIST_DIR / f"{APP_NAME}-Setup"     # --no-iso: the .exe + .bin delivered as loose files
APP_ID = "{{06ff249a-9dbb-4966-97f9-ec0234b798ac}"  # never change: lets a new Setup upgrade an old install
APP_PUBLISHER = "MemoLib"
ISCC_CANDIDATES = [
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
    Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
    Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
]
# Optional weight components shown in the wizard: (name, description, glob under
# Weights/, ticked by default). A file goes to the first match; leftovers -> "other".
WEIGHT_COMPONENTS = [
    ("dinov3_vith", "DINOv3 ViT-H+ (DinoV3PMT, very large)", "MetaWeights/dinov3_vith*", False),
    ("dinov3_vit", "DINOv3 ViT-S / S+ / B / L (DinoV3PMT)", "MetaWeights/dinov3_vit*", True),
    ("dinov3_convnext", "DINOv3 ConvNeXt (DinoV3ConvNextUperNet)", "MetaWeights/dinov3_convnext*", True),
    ("flashinternimage", "FlashInternImage-Mask2Former", "FlashInternImage/*", True),
    ("paddleocr", "PaddleOCR v5 recognition", "PaddleWeights/*", True),
]
# Folders next to the exe holding user data: never wiped on upgrade, kept on uninstall.
USER_DATA_DIRS = {"Configs", "Weights", "TrainResult", "Logs"}


def _canon(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _log(msg: str = ""):
    print(msg, flush=True)


# ── 1. Decide what to bundle ─────────────────────────────────────────────────

def compute_plan() -> dict:
    top_to_dists = md.packages_distributions()
    dist_names = sorted({d.metadata["Name"] for d in md.distributions() if d.metadata["Name"]},
                        key=str.lower)
    keep_dists = [n for n in dist_names if _canon(n) not in SKIP_DISTS]
    keep_canon = {_canon(n) for n in keep_dists}

    packages, modules = [], []
    for top in sorted(top_to_dists, key=str.lower):
        if not top.isidentifier() or top in SKIP_NAMES:
            continue
        if not any(_canon(d) in keep_canon for d in top_to_dists[top]):
            continue
        try:
            spec = importlib.util.find_spec(top)
        except Exception:
            spec = None
        if spec is None:
            continue
        (packages if spec.submodule_search_locations is not None else modules).append(top)

    stdlib_packages, stdlib_modules = [], []
    for name in sorted(sys.stdlib_module_names):
        if name in STDLIB_SKIP or name.startswith(("_test", "__")):
            continue
        try:
            spec = importlib.util.find_spec(name)
        except Exception:
            spec = None
        if spec is None:
            continue  # not available on Windows (posix, curses, ...)
        if spec.submodule_search_locations is not None:
            stdlib_packages.append(name)
        else:
            stdlib_modules.append(name)

    local = []
    for pkg in LOCAL_PACKAGES:
        local.append(pkg)
        local += [f"{pkg}.{p.stem}" for p in sorted((ROOT / pkg).glob("*.py")) if p.stem != "__init__"]

    return {
        "app_name": APP_NAME,
        "root": str(ROOT),
        "main": str(ROOT / "main.py"),
        "rthook": str(WORK_DIR / "rthook_memotrainer.py"),
        "packages": packages,
        "modules": modules,
        "dists": keep_dists,
        "stdlib_packages": stdlib_packages,
        "stdlib_modules": stdlib_modules,
        "hidden": EXTRA_HIDDEN + local,
        "collection_mode": COLLECTION_MODE,
        "data_excludes": DATA_EXCLUDES,
    }


# ── 2. Generated PyInstaller spec + runtime hook ─────────────────────────────

SPEC_TEMPLATE = r'''# Auto-generated by installer.py - edit installer.py instead.
import sys
from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

PLAN = @@PLAN@@
sys.path.insert(0, PLAN["root"])

datas, binaries = [], []
hiddenimports = PLAN["hidden"] + PLAN["modules"] + PLAN["stdlib_modules"]

# One failing package must not abort the whole build -> collect each separately.
for i, pkg in enumerate(PLAN["packages"], 1):
    print(f"[installer] collect_all {i}/{len(PLAN['packages'])}: {pkg}", flush=True)
    try:
        d, b, h = collect_all(pkg, exclude_datas=PLAN["data_excludes"])
    except Exception as exc:
        print(f"[installer] WARN collect_all({pkg!r}) failed: {exc!r}", flush=True)
        continue
    datas += d
    binaries += b
    hiddenimports += h

for pkg in PLAN["stdlib_packages"]:
    try:
        hiddenimports += collect_submodules(pkg, filter=lambda n: ".test" not in n)
    except Exception as exc:
        print(f"[installer] WARN collect_submodules({pkg!r}) failed: {exc!r}", flush=True)

for dist in PLAN["dists"]:
    try:
        datas += copy_metadata(dist)
    except Exception as exc:
        print(f"[installer] WARN copy_metadata({dist!r}) failed: {exc!r}", flush=True)

a = Analysis(
    [PLAN["main"]],
    pathex=[PLAN["root"]],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[PLAN["rthook"]],
    excludes=[],
    noarchive=False,
    optimize=0,
    module_collection_mode=PLAN["collection_mode"],  # overrides hook settings
)
# Drop compile-time files whatever hook collected them.
_drop = tuple(p.replace("**/*", "") for p in PLAN["data_excludes"])  # ".lib", ".h", ...
a.datas = [e for e in a.datas if not e[0].lower().endswith(_drop)]
a.binaries = [e for e in a.binaries if not e[0].lower().endswith(_drop)]
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=PLAN["app_name"],
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,                 # UPX corrupts CUDA / torch DLLs
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    contents_directory=".",    # flat layout: data folders live next to the exe
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, upx_exclude=[],
               name=PLAN["app_name"])
'''

RTHOOK_SOURCE = r'''# Auto-generated by installer.py - PyInstaller runtime hook, runs before main.py.
import os
import sys


def _mt_app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.getcwd()


def _mt_seed_torch_hub():
    """Copy the bundled torch.hub repos/checkpoints into the user's hub cache once,
    so torch.hub.load('facebookresearch/dinov3', ...) works offline."""
    src = os.path.join(_mt_app_dir(), "torch_hub")
    if not os.path.isdir(src):
        return
    import shutil
    torch_home = os.path.expanduser(os.getenv(
        "TORCH_HOME", os.path.join(os.getenv("XDG_CACHE_HOME", "~/.cache"), "torch")))
    hub = os.path.join(torch_home, "hub")
    for name in os.listdir(src):
        s, d = os.path.join(src, name), os.path.join(hub, name)
        try:
            if not os.path.isdir(s):
                continue
            if name == "checkpoints":
                os.makedirs(d, exist_ok=True)
                for f in os.listdir(s):
                    if not os.path.exists(os.path.join(d, f)):
                        tmp = os.path.join(d, f + ".partial")
                        shutil.copy2(os.path.join(s, f), tmp)
                        os.replace(tmp, os.path.join(d, f))
            elif not os.path.exists(d):
                tmp = d + ".partial"
                shutil.rmtree(tmp, ignore_errors=True)
                shutil.copytree(s, tmp)
                os.replace(tmp, d)
        except Exception:
            pass


def _mt_selfcheck(quiet):
    """MemoTrainer.exe --selfcheck [--quiet]: verify the bundle, write selfcheck.log, exit."""
    import importlib
    import time
    import traceback

    app_dir = _mt_app_dir()
    log_path = os.path.join(app_dir, "selfcheck.log")
    devnull = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = devnull
    if sys.stderr is None:
        sys.stderr = devnull
    os.environ.setdefault("ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS", "1")

    lines, fails, warns = [], [], []

    class _Warn(Exception):
        pass

    def step(name, fn):
        t0 = time.time()
        try:
            info = fn()
            lines.append(f"[ OK ] {name}" + (f" - {info}" if info else "") + f"  ({time.time() - t0:.1f}s)")
        except _Warn as w:
            warns.append(name)
            lines.append(f"[WARN] {name} - {w}")
        except BaseException as exc:  # SystemExit from libraries too
            fails.append(name)
            lines.append(f"[FAIL] {name}: {exc!r}")
            tb = traceback.format_exc().strip().splitlines()
            lines.extend("         " + ln for ln in tb[-10:])

    # CUDA extensions (mmcv, DCNv4) report kernel launch errors with a C printf and
    # carry on with garbage output. A windowed exe has no console, so route the C-level
    # stdout/stderr into a temp file and put it in the report.
    import tempfile
    native = tempfile.TemporaryFile()
    for fd in (1, 2):
        try:
            os.dup2(native.fileno(), fd)
        except OSError:
            pass

    def _native_output():
        try:
            import ctypes
            ctypes.CDLL("ucrtbase").fflush(None)
        except Exception:
            pass
        native.seek(0)
        return native.read().decode("utf-8", "replace").strip()

    def _torch():
        import torch
        if not torch.cuda.is_available():
            return f"torch {torch.__version__} (built for CUDA {torch.version.cuda}), NO CUDA DEVICE"
        import ctypes
        drv = ctypes.c_int(0)
        try:
            ctypes.WinDLL("nvcuda").cuDriverGetVersion(ctypes.byref(drv))
        except Exception:
            pass
        cc = torch.cuda.get_device_capability(0)
        return (f"torch {torch.__version__} (built for CUDA {torch.version.cuda}), "
                f"{torch.cuda.get_device_name(0)} sm_{cc[0]}{cc[1]}, "
                f"driver supports CUDA {drv.value // 1000}.{drv.value % 1000 // 10}")

    def _driver():
        import subprocess
        smi = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
        if not os.path.exists(smi):
            raise _Warn("nvidia-smi.exe not found")
        out = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60, creationflags=0x08000000).stdout
        return "; ".join(ln.strip() for ln in out.splitlines() if ln.strip())

    def _need_cuda():
        import torch
        if not torch.cuda.is_available():
            raise _Warn("skipped: torch.cuda.is_available() is False")
        return torch

    def _compare(name, got, ref, tol):
        """Max error relative to the reference's largest value; raise if above tol."""
        got, ref = got.detach().double().cpu(), ref.detach().double().cpu()
        import torch
        if not torch.isfinite(got).all():
            raise RuntimeError(f"{name}: CUDA result has NaN/Inf")
        err = float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-12))
        if err > tol:
            raise RuntimeError(f"{name}: CUDA differs from the PyTorch reference, rel err {err:.2e} > {tol:.0e}")
        return f"{name} {err:.1e}"

    step("torch", _torch)
    step("NVIDIA driver", _driver)

    model_info = {}

    def _app_constants():
        model_info.update(importlib.import_module("app.constants").MODEL_INFO)
        return f"{len(model_info)} models"

    step("app.constants", _app_constants)

    for model_name, info in model_info.items():
        def _model(info=info):
            for mod_key, cls_key in (("config_module", "config_class"),
                                     ("arch_enum_module", "arch_enum_class"),
                                     ("model_module", "model_class")):
                if info.get(mod_key):
                    mod = importlib.import_module(info[mod_key])
                    if info.get(cls_key):
                        getattr(mod, info[cls_key])
        step(f"import {model_name}", _model)

    for sub in ("MetaWeights", "FlashInternImage", "PaddleWeights"):
        def _weights(sub=sub):
            folder = os.path.join(app_dir, "Weights", sub)
            files = [f for f in os.listdir(folder) if f.endswith(".pth")] if os.path.isdir(folder) else []
            if not files:
                raise _Warn(f"no .pth in {folder} - models needing these pretrained weights will fail")
            return f"{len(files)} .pth files"
        step(f"Weights/{sub}", _weights)

    def _dinov3_hub():
        from MemoLib.Model.DinoV3PMT.DinoV3PMT import _load_dinov3_vit_backbone
        m = _load_dinov3_vit_backbone("dinov3_vits16")
        return f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params"

    step("DinoV3PMT backbone via torch.hub (dinov3_vits16)", _dinov3_hub)

    # Kernel correctness: run each CUDA op forward + backward on random data and compare
    # with the pure-PyTorch reference computed on the CPU in float64. A broken kernel
    # (wrong GPU arch, driver problem) shows up here instead of as a model that never learns.
    def _msda():
        torch = _need_cuda()
        from mmcv.ops.multi_scale_deform_attn import (MultiScaleDeformableAttnFunction,
                                                      multi_scale_deformable_attn_pytorch)
        g = torch.Generator().manual_seed(0)
        bs, heads, dims, points, queries = 2, 8, 32, 4, 300
        shapes = torch.tensor([[32, 32], [16, 16], [8, 8]], dtype=torch.long)
        starts = torch.cat((shapes.new_zeros(1), shapes.prod(1).cumsum(0)[:-1]))
        levels, keys = len(shapes), int(shapes.prod(1).sum())
        value = torch.rand(bs, keys, heads, dims, generator=g)
        loc = torch.rand(bs, queries, heads, levels, points, 2, generator=g)
        attn = torch.rand(bs, queries, heads, levels, points, generator=g) + 1e-5
        attn = attn / attn.sum((-1, -2), keepdim=True)
        grad = torch.rand(bs, queries, heads * dims, generator=g)

        cu = [t.cuda().requires_grad_() for t in (value, loc, attn)]
        out = MultiScaleDeformableAttnFunction.apply(cu[0], shapes.cuda(), starts.cuda(), cu[1], cu[2], 64)
        out.backward(grad.cuda())
        torch.cuda.synchronize()
        ref = [t.double().requires_grad_() for t in (value, loc, attn)]
        ref_out = multi_scale_deformable_attn_pytorch(ref[0], shapes, ref[1], ref[2])
        ref_out.backward(grad.double())
        return ", ".join([_compare("fwd", out, ref_out, 1e-4)]
                         + [_compare(f"grad_{n}", c.grad, r.grad, 1e-3)
                            for n, c, r in zip(("value", "loc", "attn"), cu, ref)])

    step("mmcv CUDA MultiScaleDeformableAttention vs PyTorch reference", _msda)

    def _dcnv4():
        torch = _need_cuda()
        import torch.nn.functional as F
        from DCNv4.functions import DCNv4Function
        g = torch.Generator().manual_seed(0)
        n, h, w, groups, dims, k = 2, 24, 24, 4, 16, 9
        x = torch.rand(n, h, w, groups * dims, generator=g)
        offset = (torch.rand(n, h, w, groups * k * 2, generator=g) * 2 - 1) * 3
        mask = torch.rand(n, h, w, groups * k, generator=g)
        grad = torch.rand(n, h, w, groups * dims, generator=g)

        # DCNv4 layout per group: [K*2 offsets][K masks], padded to a multiple of 8.
        om = torch.cat([offset.unflatten(-1, (groups, k * 2)), mask.unflatten(-1, (groups, k))], -1).flatten(-2)
        om = F.pad(om, (0, (-om.shape[-1]) % 8))
        x_cu, om_cu = x.cuda().requires_grad_(), om.cuda().requires_grad_()
        out = DCNv4Function.apply(x_cu, om_cu, 3, 3, 1, 1, 1, 1, 1, 1, groups, dims, 1.0, 256, 0)
        out.backward(grad.cuda())
        torch.cuda.synchronize()
        g_om = om_cu.grad[..., :groups * k * 3].unflatten(-1, (groups, k * 3))

        # Reference: DCNv3's pure-PyTorch core (OpenGVLab/DCNv4 tests use the same).
        xr, offr, maskr = (t.double().requires_grad_() for t in (x, offset, mask))
        xp = F.pad(xr, [0, 0, 1, 1, 1, 1])
        _, hp, wp, _ = xp.shape
        ys, xs = torch.meshgrid(torch.linspace(1.5, 1.5 + h - 1, h, dtype=torch.float64),
                                torch.linspace(1.5, 1.5 + w - 1, w, dtype=torch.float64), indexing="ij")
        ref_pts = torch.stack((xs.reshape(-1) / wp, ys.reshape(-1) / hp), -1).reshape(1, h, w, 1, 2)
        gx, gy = torch.meshgrid(torch.linspace(-1, 1, 3, dtype=torch.float64),
                                torch.linspace(-1, 1, 3, dtype=torch.float64), indexing="ij")
        dil = torch.stack([gx / wp, gy / hp], -1).reshape(-1, 1, 2).repeat(1, groups, 1).permute(1, 0, 2)
        dil = dil.reshape(1, 1, 1, groups * k, 2)
        norm = torch.tensor([wp, hp], dtype=torch.float64).reshape(1, 1, 1, 2).repeat(1, 1, 1, groups * k)
        loc = (ref_pts + dil).repeat(n, 1, 1, 1, 1).flatten(3, 4) + offr / norm
        grid = (2 * loc - 1).view(n, h * w, groups, k, 2).transpose(1, 2).flatten(0, 1)
        inp = xp.view(n, hp * wp, groups * dims).transpose(1, 2).reshape(n * groups, dims, hp, wp)
        sampled = F.grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        m = maskr.view(n, h * w, groups, k).transpose(1, 2).reshape(n * groups, 1, h * w, k)
        ref_out = (sampled * m).sum(-1).view(n, groups * dims, h * w).transpose(1, 2).reshape(n, h, w, -1)
        ref_out.backward(grad.double())
        return ", ".join([
            _compare("fwd", out, ref_out, 1e-4),
            _compare("grad_input", x_cu.grad, xr.grad, 1e-3),
            _compare("grad_offset", g_om[..., :k * 2].flatten(-2), offr.grad, 1e-3),
            _compare("grad_mask", g_om[..., k * 2:].flatten(-2), maskr.grad, 1e-3)])

    step("DCNv4 CUDA op vs PyTorch reference", _dcnv4)

    def _flash():
        torch = _need_cuda()
        from MemoLib.Model.FlashInternImageMask2Former.FlashInternImageMask2FormerConfig import TrainingConfig
        from MemoLib.Model.FlashInternImageMask2Former._model_builder import build_flash_mask2former
        model = build_flash_mask2former(TrainingConfig(), 2).cuda()
        with torch.no_grad():
            feats = model.extract_feat(torch.randn(1, 3, 256, 256, device="cuda"))
        torch.cuda.synchronize()
        return "backbone feats " + ", ".join(str(tuple(f.shape)) for f in feats)

    step("FlashInternImage-T build + backbone forward", _flash)

    def _native():
        text = _native_output()
        kernel_errors = [ln for ln in text.splitlines()
                         if "error in" in ln.lower() or "no kernel image" in ln.lower()]
        if kernel_errors:
            raise RuntimeError("CUDA kernel errors printed by extensions:\n" + "\n".join(kernel_errors[:20]))
        return ""

    step("no CUDA kernel errors printed by the C extensions", _native)
    text = _native_output()
    if text:
        lines.extend(["", "Native stdout/stderr during the checks (last 40 lines):"]
                     + ["    " + ln for ln in text.splitlines()[-40:]])

    status = "FAILED" if fails else "PASSED"
    header = [f"MemoTrainer selfcheck {status}: {len(fails)} failed, {len(warns)} warnings",
              f"exe: {sys.executable}", ""]
    report = "\n".join(header + lines) + "\n"
    try:
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write(report)
    except Exception:
        pass
    if not quiet:
        try:
            import ctypes
            summary = "\n".join(header[:1] + [ln for ln in lines if not ln.startswith(" ")])
            ctypes.windll.user32.MessageBoxW(
                None, summary + f"\n\nFull log: {log_path}", "MemoTrainer selfcheck",
                0x10 if fails else 0x40)
        except Exception:
            pass
    os._exit(1 if fails else 0)


def _mt_run_script():
    """MemoTrainer.exe --run-script FILE.py [args...]: run a Python file inside the bundled
    environment (same torch / mmcv / DCNv4 / MemoLib as the app) for diagnostics on a
    target machine. Python and C-level output go to FILE.log; exit code = the script's."""
    i = sys.argv.index("--run-script")
    if i + 1 >= len(sys.argv):
        os._exit(2)
    script = os.path.abspath(sys.argv[i + 1])
    log = open(os.path.splitext(script)[0] + ".log", "w", encoding="utf-8", buffering=1)
    for fd in (1, 2):
        try:
            os.dup2(log.fileno(), fd)
        except OSError:
            pass
    sys.stdout = sys.stderr = log
    sys.argv = [script] + sys.argv[i + 2:]
    import runpy
    import traceback
    code = 0
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except BaseException:
        traceback.print_exc()
        code = 1
    try:
        import ctypes
        ctypes.CDLL("ucrtbase").fflush(None)
    except Exception:
        pass
    log.flush()
    os._exit(code)


if "--multiprocessing-fork" not in sys.argv:
    _mt_seed_torch_hub()
if "--selfcheck" in sys.argv:
    _mt_selfcheck("--quiet" in sys.argv)
if "--run-script" in sys.argv and "--multiprocessing-fork" not in sys.argv:
    _mt_run_script()
'''


def write_build_files(plan: dict) -> Path:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    Path(plan["rthook"]).write_text(RTHOOK_SOURCE, encoding="utf-8")
    spec_path = WORK_DIR / f"{APP_NAME}.spec"
    spec_path.write_text(SPEC_TEMPLATE.replace("@@PLAN@@", repr(plan)), encoding="utf-8")
    return spec_path


def run_pyinstaller(spec_path: Path):
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm",
           "--distpath", str(DIST_DIR), "--workpath", str(WORK_DIR / "work"),
           "--log-level", "WARN", str(spec_path)]
    _log(f"\n> {' '.join(cmd)}")
    _log("  (collecting the whole venv takes a long time - expect 20-60 min)")
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    if rc != 0:
        _log(f"\nPyInstaller failed with exit code {rc}")
        sys.exit(rc)
    _log(f"\nPyInstaller done in {(time.time() - t0) / 60:.1f} min")


# ── 3. Runtime data next to the exe ──────────────────────────────────────────

def sync_tree(src: Path, dst: Path):
    """Copy src -> dst, skipping files that already exist with the same size."""
    copied = 0
    for f in src.rglob("*"):
        if not f.is_file() or "__pycache__" in f.parts:
            continue
        target = dst / f.relative_to(src)
        if target.exists() and target.stat().st_size == f.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
        copied += 1
    _log(f"  {src} -> {dst}  ({copied} files copied)")


def torch_hub_dir() -> Path:
    cache = os.getenv("XDG_CACHE_HOME", "~/.cache")
    return Path(os.path.expanduser(os.getenv("TORCH_HOME", os.path.join(cache, "torch")))) / "hub"


def copy_runtime_data(args):
    _log("\nCopying runtime data next to the exe ...")
    for name in DATA_DIRS:
        if (ROOT / name).is_dir():
            sync_tree(ROOT / name, OUT_DIR / name)
    if args.no_weights:
        _log(f"  skipped {WEIGHTS_DIR}/ (--no-weights) - copy it next to the exe yourself")
    elif (ROOT / WEIGHTS_DIR).is_dir():
        sync_tree(ROOT / WEIGHTS_DIR, OUT_DIR / WEIGHTS_DIR)
    for pt in sorted(ROOT.glob("*.pt")):  # yolo base weights used by Ultralytics (cwd lookup)
        shutil.copy2(pt, OUT_DIR / pt.name)
        _log(f"  {pt.name}")

    hub = torch_hub_dir()
    repos = sorted(p for p in hub.glob("facebookresearch_*") if p.is_dir()) if hub.is_dir() else []
    if not repos:
        _log(f"  WARN no torch.hub repos in {hub} - DinoV3 models will need internet on first run")
    for repo in repos:
        sync_tree(repo, OUT_DIR / "torch_hub" / repo.name)
    if args.hub_checkpoints and (hub / "checkpoints").is_dir():
        sync_tree(hub / "checkpoints", OUT_DIR / "torch_hub" / "checkpoints")


# ── 4. Verify the frozen app ─────────────────────────────────────────────────

def selfcheck(app_dir: Path = OUT_DIR) -> int:
    exe = app_dir / f"{APP_NAME}.exe"
    if not exe.exists():
        _log(f"\nNot built yet: {exe}")
        return 1
    log_path = app_dir / "selfcheck.log"
    log_path.unlink(missing_ok=True)
    _log(f"\nRunning selfcheck: {exe} --selfcheck --quiet")
    try:
        rc = subprocess.run([str(exe), "--selfcheck", "--quiet"], cwd=app_dir, timeout=1800).returncode
    except subprocess.TimeoutExpired:
        _log("Selfcheck timed out after 30 min")
        return 1
    if log_path.exists():
        _log(log_path.read_text(encoding="utf-8"))
    else:
        _log(f"selfcheck.log was not written (exit code {rc}) - the exe crashed before the check ran")
        return rc or 1
    return rc


# ── 5. Offline Setup wizard (Inno Setup) ─────────────────────────────────────

def find_iscc():
    for p in ISCC_CANDIDATES:
        if p.is_file():
            return p
    found = shutil.which("ISCC")
    return Path(found) if found else None


def _q(value) -> str:
    """Quote a value for an .iss parameter."""
    value = str(value)
    if "{" in value or "}" in value:
        raise ValueError(f"braces are Inno Setup constants, rename: {value}")
    return '"' + value.replace('"', '""') + '"'


def weight_components(weights_dir: Path):
    """[(name, description, [files], ticked)] for every weight group that has files."""
    groups = {name: [] for name, *_ in WEIGHT_COMPONENTS}
    other = []
    for f in sorted(weights_dir.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(weights_dir).as_posix()
        for name, _, pattern, _ in WEIGHT_COMPONENTS:
            if fnmatch.fnmatch(rel, pattern):
                groups[name].append(f)
                break
        else:
            other.append(f)
    comps = [(n, d, groups[n], on) for n, d, _, on in WEIGHT_COMPONENTS if groups[n]]
    if other:
        comps.append(("other", "Other weights", other, True))
    return comps


def write_iss(version: str, with_weights: bool, slice_gb: float) -> Path:
    weights_dir = OUT_DIR / WEIGHTS_DIR
    weights = weight_components(weights_dir) if with_weights and weights_dir.is_dir() else []
    app_dirs = sorted(p.name for p in OUT_DIR.iterdir() if p.is_dir() and p.name not in USER_DATA_DIRS)
    ext_excludes = [p.replace("**/", "") for p in DATA_EXCLUDES]  # "*.lib", ...
    excludes = ",".join([f"\\{d}\\*" for d in sorted(USER_DATA_DIRS)]
                        + ["\\selfcheck.log", "__pycache__\\*"] + ext_excludes)
    block_threads = max(1, min(8, (os.cpu_count() or 2) // 2))
    slice_size = "max" if slice_gb <= 0 else str(int(slice_gb * 1000 ** 3))
    license_file = ROOT / "LICENSE"

    L = [
        "; Auto-generated by installer.py - edit installer.py instead.",
        "[Setup]",
        f"AppId={APP_ID}",
        f"AppName={APP_NAME}",
        f"AppVersion={version}",
        f"AppVerName={APP_NAME} {version}",
        f"AppPublisher={APP_PUBLISHER}",
        # Per-user install, no UAC: the app writes TrainResult/, Logs/, Configs/ next to
        # its exe, so it must live somewhere the user can write (not Program Files).
        "PrivilegesRequired=lowest",
        f"DefaultDirName={{autopf}}\\{APP_NAME}",  # = %LOCALAPPDATA%\Programs\MemoTrainer
        f"DefaultGroupName={APP_NAME}",
        "DisableProgramGroupPage=yes",
        "ArchitecturesAllowed=x64compatible",
        "ArchitecturesInstallIn64BitMode=x64compatible",
        f"UninstallDisplayIcon={{app}}\\{APP_NAME}.exe",
        f"UninstallDisplayName={APP_NAME} {version}",
        "WizardStyle=modern",
        f"OutputDir={STAGE_DIR}",
        f"OutputBaseFilename={APP_NAME}-Setup-{version}",
        "Compression=lzma2/normal",
        "SolidCompression=yes",
        "LZMAUseSeparateProcess=yes",
        f"LZMANumBlockThreads={block_threads}",
        # Windows cannot run an .exe > 4 GB -> data goes to Setup-*.bin slices.
        "DiskSpanning=yes",
        f"DiskSliceSize={slice_size}",
        "SlicesPerDisk=1",
    ]
    if license_file.is_file():
        L.append(f"LicenseFile={license_file}")

    L += ["", "[Languages]", 'Name: "english"; MessagesFile: "compiler:Default.isl"',
          "", "[Types]",
          'Name: "recommended"; Description: "Recommended (app + common pretrained weights)"',
          'Name: "full"; Description: "Full (app + all pretrained weights)"',
          'Name: "compact"; Description: "App only (no pretrained weights)"',
          'Name: "custom"; Description: "Custom"; Flags: iscustom',
          "", "[Components]",
          f'Name: "main"; Description: "{APP_NAME} app + all libraries (CUDA, PyTorch, mmcv, DCNv4, ...)"; '
          'Types: recommended full compact custom; Flags: fixed']
    if weights:
        L.append('Name: "weights"; Description: "Pretrained weights (Weights\\)"; Types: recommended full')
        for name, desc, _, ticked in weights:
            types = "recommended full" if ticked else "full"
            L.append(f'Name: "weights\\{name}"; Description: {_q(desc)}; Types: {types}')

    L += ["", "[Tasks]",
          'Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"',
          "", "[InstallDelete]",
          "; Upgrade over an older build: drop its package folders so stale files / old",
          "; *.dist-info versions don't mix with the new ones. User data folders are untouched.",
          f'Type: filesandordirs; Name: "{{app}}\\*.dist-info"; Check: IsExistingInstall']
    for d in app_dirs:
        if not d.endswith(".dist-info"):
            _q(d)  # validates the name
            L.append(f'Type: filesandordirs; Name: "{{app}}\\{d}"; Check: IsExistingInstall')

    L += ["", "[Files]",
          f'Source: {_q(f"{OUT_DIR}{os.sep}*")}; DestDir: "{{app}}"; Excludes: {_q(excludes)}; '
          "Flags: ignoreversion recursesubdirs createallsubdirs; Components: main"]
    if (OUT_DIR / "Configs").is_dir():
        L.append(f'Source: {_q(OUT_DIR / "Configs" / "*")}; DestDir: "{{app}}\\Configs"; '
                 "Flags: onlyifdoesntexist uninsneveruninstall recursesubdirs createallsubdirs; Components: main")
    for name, _, files, _ in weights:
        for f in files:
            dest = "{app}\\" + str(f.parent.relative_to(OUT_DIR))
            # .pth tensors barely compress; storing them is far faster to build and install.
            L.append(f'Source: {_q(f)}; DestDir: "{dest}"; '
                     f'Flags: ignoreversion nocompression solidbreak; Components: weights\\{name}')

    L += ["", "[Icons]",
          f'Name: "{{group}}\\{APP_NAME}"; Filename: "{{app}}\\{APP_NAME}.exe"; WorkingDir: "{{app}}"',
          f'Name: "{{group}}\\{APP_NAME} selfcheck"; Filename: "{{app}}\\{APP_NAME}.exe"; '
          'Parameters: "--selfcheck"; WorkingDir: "{app}"',
          f'Name: "{{group}}\\{{cm:UninstallProgram,{APP_NAME}}}"; Filename: "{{uninstallexe}}"',
          f'Name: "{{autodesktop}}\\{APP_NAME}"; Filename: "{{app}}\\{APP_NAME}.exe"; WorkingDir: "{{app}}"; '
          'Tasks: desktopicon',
          "", "[Run]",
          f'Filename: "{{app}}\\{APP_NAME}.exe"; Parameters: "--selfcheck"; WorkingDir: "{{app}}"; '
          'Description: "Verify the installation (selfcheck, takes a few minutes)"; '
          "Flags: postinstall skipifsilent unchecked",
          f'Filename: "{{app}}\\{APP_NAME}.exe"; WorkingDir: "{{app}}"; '
          f'Description: "{{cm:LaunchProgram,{APP_NAME}}}"; Flags: nowait postinstall skipifsilent',
          "", "[UninstallDelete]",
          "; Created at run time: transformers runs from .py files and writes __pycache__.",
          'Type: filesandordirs; Name: "{app}\\transformers"',
          'Type: files; Name: "{app}\\selfcheck.log"',
          "", "[Code]",
          "function IsExistingInstall(): Boolean;",
          "begin",
          f"  Result := FileExists(ExpandConstant('{{app}}\\{APP_NAME}.exe'));",
          "end;",
          "",
          "function InitializeSetup(): Boolean;",
          "begin",
          "  Result := True;",
          "  if not FileExists(ExpandConstant('{sys}\\nvcuda.dll')) then",
          "    Result := SuppressibleMsgBox('No NVIDIA driver found (nvcuda.dll is missing).' + #13#10 +",
          f"      '{APP_NAME} needs an NVIDIA GPU with a driver supporting CUDA 12.9 to train models.' + #13#10#13#10 +",
          "      'Continue anyway?', mbConfirmation, MB_YESNO, IDYES) = IDYES;",
          "end;"]

    iss = WORK_DIR / f"{APP_NAME}.iss"
    iss.parent.mkdir(parents=True, exist_ok=True)
    iss.write_text("\n".join(L) + "\n", encoding="utf-8-sig")
    return iss


def build_setup(iscc: Path, version: str, with_weights: bool, slice_gb: float) -> Path:
    if not (OUT_DIR / f"{APP_NAME}.exe").exists():
        sys.exit(f"Nothing to pack, build the exe first: {OUT_DIR}")
    iss = write_iss(version, with_weights, slice_gb)
    shutil.rmtree(STAGE_DIR, ignore_errors=True)  # stale exe / slices from earlier runs
    STAGE_DIR.mkdir(parents=True)
    _log(f"\nPacking Setup with Inno Setup: {iss}")
    _log("  (LZMA2 over ~9 GB of libraries - expect 15-40 min)")
    t0 = time.time()
    rc = subprocess.run([str(iscc), "/Qp", str(iss)], cwd=WORK_DIR).returncode
    if rc != 0:
        sys.exit(f"ISCC failed with exit code {rc}")
    setup_exe = STAGE_DIR / f"{APP_NAME}-Setup-{version}.exe"
    _log(f"\nSetup done in {(time.time() - t0) / 60:.1f} min:")
    for f in sorted(STAGE_DIR.glob(f"{APP_NAME}-Setup-{version}*")):
        _log(f"  {f.name}  ({f.stat().st_size / 1024 ** 3:.2f} GB)")
    return setup_exe


# ── 6. One-file delivery: Setup .exe + .bin inside a disc image ─────────────

# IMAPI2 (built into Windows) writes the image. UDF only: ISO9660 / Joliet cannot hold
# the > 4 GB .bin, and every Windows since Vista mounts UDF 2.01 on double-click.
ISO_PS1 = r"""param([string]$Src, [string]$Iso, [string]$Label)
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
public static class MtIsoWriter {
    public static void Write(string path, object image, int blockSize, int totalBlocks) {
        IStream src = (IStream)image;
        byte[] buf = new byte[blockSize * 512];
        IntPtr pRead = Marshal.AllocHGlobal(4);
        try {
            using (FileStream dst = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20)) {
                long total = (long)blockSize * totalBlocks, done = 0;
                int step = -1;
                while (done < total) {
                    int want = (int)Math.Min(buf.Length, total - done);
                    src.Read(buf, want, pRead);
                    int got = Marshal.ReadInt32(pRead);
                    if (got <= 0) throw new IOException("IMAPI2 image stream ended early");
                    dst.Write(buf, 0, got);
                    done += got;
                    if ((int)(done * 10 / total) != step) {
                        step = (int)(done * 10 / total);
                        Console.WriteLine("  iso {0,3}%", step * 10);
                    }
                }
            }
        } finally {
            Marshal.FreeHGlobal(pRead);
        }
    }
}
'@
$fsi = New-Object -ComObject IMAPI2FS.MsftFileSystemImage
$fsi.FileSystemsToCreate = 4
$fsi.UDFRevision = 0x201
$fsi.VolumeName = $Label
$bytes = (Get-ChildItem -LiteralPath $Src -Recurse -File | Measure-Object -Property Length -Sum).Sum
$fsi.FreeMediaBlocks = [int]([math]::Ceiling($bytes / 2048) + 65536)
$fsi.Root.AddTree($Src, $false)
$img = $fsi.CreateResultImage()
[MtIsoWriter]::Write($Iso, $img.ImageStream, $img.BlockSize, $img.TotalBlocks)
"""


def _ps(command: str, capture: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                          capture_output=capture, text=True)


def _psq(value) -> str:
    """Quote a value as a PowerShell literal string."""
    return "'" + str(value).replace("'", "''") + "'"


def make_iso(version: str) -> Path:
    """Pack STAGE_DIR (Setup .exe + .bin) into dist/installer/MemoTrainer-Setup-<ver>.iso."""
    setup_name = f"{APP_NAME}-Setup-{version}.exe"
    if not (STAGE_DIR / setup_name).exists():
        sys.exit(f"Setup not built: {STAGE_DIR / setup_name}")
    label = f"{APP_NAME} {version}"
    # Explorer shows this label + the Setup icon on the mounted drive.
    (STAGE_DIR / "autorun.inf").write_text(
        f"[autorun]\r\nopen={setup_name}\r\nicon={setup_name},0\r\nlabel={label}\r\n", encoding="ascii")
    iso = DIST_DIR / f"{APP_NAME}-Setup-{version}.iso"
    iso.unlink(missing_ok=True)
    ps1 = WORK_DIR / "make_iso.ps1"
    ps1.write_text(ISO_PS1, encoding="utf-8-sig")
    staged = sum(f.stat().st_size for f in STAGE_DIR.iterdir() if f.is_file())
    _log(f"\nWriting one-file installer {iso.name} ({staged / 1024 ** 3:.1f} GB) ...")
    t0 = time.time()
    rc = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                         "-File", str(ps1), "-Src", str(STAGE_DIR), "-Iso", str(iso), "-Label", label]).returncode
    if rc != 0 or not iso.exists() or iso.stat().st_size < staged:
        iso.unlink(missing_ok=True)
        sys.exit(f"ISO creation failed (exit code {rc}); the Setup files are still in {STAGE_DIR}")
    _log(f"ISO done in {(time.time() - t0) / 60:.1f} min: {iso}  ({iso.stat().st_size / 1024 ** 3:.2f} GB)")
    # The loose files now live inside the .iso; drop them and any older two-file Setup.
    shutil.rmtree(STAGE_DIR, ignore_errors=True)
    shutil.rmtree(SETUP_DIR, ignore_errors=True)
    return iso


def verify_iso(iso: Path, version: str) -> int:
    """Mount the .iso like a user double-clicking it, then run verify_setup from the mounted drive."""
    _log(f"\nMounting {iso.name}")
    r = _ps(f"(Mount-DiskImage -ImagePath {_psq(iso)} -StorageType ISO -PassThru | Get-Volume).DriveLetter")
    letter = r.stdout.strip()
    if r.returncode != 0 or len(letter) != 1:
        _log(f"  mount failed: {(r.stderr or r.stdout).strip()}")
        _ps(f"Dismount-DiskImage -ImagePath {_psq(iso)}")
        return 1
    try:
        drive = Path(f"{letter}:\\")
        _log("  " + ", ".join(sorted(f"{p.name} ({p.stat().st_size / 1024 ** 3:.2f} GB)" for p in drive.iterdir())))
        return verify_setup(drive / f"{APP_NAME}-Setup-{version}.exe")
    finally:
        _ps(f"Dismount-DiskImage -ImagePath {_psq(iso)} | Out-Null")


def verify_setup(setup_exe: Path) -> int:
    """Silent install, run the installed selfcheck, then uninstall.

    Installs into %TEMP% - the system drive, like the real default (%LOCALAPPDATA%\\Programs).
    Reading a mounted .iso while writing the install onto the SAME slow (SMR) hard disk
    can stall the virtual DVD drive past its timeout -> "The device is not ready".
    """
    target = Path(os.environ.get("TEMP") or WORK_DIR) / f"{APP_NAME}-setup-test"
    shutil.rmtree(target, ignore_errors=True)
    _log(f"\nTest install (silent, default components) -> {target}")
    rc = subprocess.run([str(setup_exe), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/TASKS=",
                         f"/DIR={target}", f"/LOG={WORK_DIR / 'setup-test-install.log'}"]).returncode
    if rc != 0:
        _log(f"Setup exited with code {rc}, see {WORK_DIR / 'setup-test-install.log'}")
        return rc
    _log(f"  installed {folder_size_gb(target):.1f} GB")
    rc = selfcheck(target)

    uninstaller = target / "unins000.exe"
    _log(f"\nTest uninstall: {uninstaller}")
    subprocess.run([str(uninstaller), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"])
    deadline = time.time() + 600  # the uninstaller relaunches itself from %TEMP% and returns early
    while uninstaller.exists() and time.time() < deadline:
        time.sleep(2)
    left = [p.relative_to(target).as_posix() for p in target.rglob("*")] if target.exists() else []
    _log("  uninstall left: " + (", ".join(left[:20]) if left else "nothing"))
    shutil.rmtree(target, ignore_errors=True)
    return rc


def folder_size_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1024 ** 3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-weights", action="store_true", help="do not copy Weights/ next to the exe")
    ap.add_argument("--hub-checkpoints", action="store_true",
                    help="also copy the torch hub checkpoints/ folder (dinov2, efficientnet ... downloads)")
    ap.add_argument("--skip-check", action="store_true", help="do not run the exe selfcheck after building")
    ap.add_argument("--check-only", action="store_true", help="only run the selfcheck on an existing build")
    ap.add_argument("--no-setup", action="store_true", help="build the exe folder only, no Setup wizard")
    ap.add_argument("--setup-only", action="store_true", help="re-pack the Setup from the existing exe folder")
    ap.add_argument("--verify-setup", action="store_true",
                    help="after packing: mount the .iso, silent test install, selfcheck the installed app, uninstall")
    ap.add_argument("--no-iso", action="store_true",
                    help=f"deliver the Setup as loose .exe + .bin files in {SETUP_DIR} instead of one .iso")
    ap.add_argument("--version", default="{d.year}.{d.month}.{d.day}".format(d=datetime.date.today()),
                    help="version shown in the Setup / Apps & features (default: today's date)")
    ap.add_argument("--slice-gb", type=float, default=0,
                    help="with --no-iso: split the Setup data into .bin files of this size (e.g. 3.9 for "
                         "FAT32 USB sticks); default 0 = a single .bin next to the Setup .exe")
    args = ap.parse_args()

    # The plan must be computed from the venv's site-packages, so always run inside venv.
    if Path(sys.prefix).resolve() != VENV_DIR.resolve():
        if not VENV_PY.exists():
            sys.exit(f"venv not found: {VENV_PY}")
        _log(f"Re-launching with {VENV_PY}")
        sys.exit(subprocess.run([str(VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]]).returncode)

    if args.check_only:
        sys.exit(selfcheck())

    iscc = None
    if not args.no_setup:
        iscc = find_iscc()
        if iscc is None:
            msg = "Inno Setup 6 not found (needed for the Setup wizard): winget install JRSoftware.InnoSetup"
            if args.setup_only:
                sys.exit(msg)
            _log(f"WARN {msg} - building the exe folder only")

    rc = 0
    if not args.setup_only:
        try:
            import PyInstaller  # noqa: F401
        except ImportError:
            sys.exit(f"PyInstaller is not installed in venv: {VENV_PY} -m pip install pyinstaller")

        plan = compute_plan()
        _log(f"Bundling {len(plan['packages'])} packages + {len(plan['modules'])} modules "
             f"from {len(plan['dists'])} distributions in {VENV_DIR}")
        _log("  " + ", ".join(plan["packages"]))
        spec_path = write_build_files(plan)
        _log(f"Spec: {spec_path}")

        run_pyinstaller(spec_path)
        copy_runtime_data(args)
        rc = 0 if args.skip_check else selfcheck()
        _log(f"\nApp folder: {OUT_DIR}  ({folder_size_gb(OUT_DIR):.1f} GB)")

    if iscc is not None:
        setup_exe = build_setup(iscc, args.version, not args.no_weights, args.slice_gb)
        if args.no_iso:
            shutil.rmtree(SETUP_DIR, ignore_errors=True)
            shutil.move(str(STAGE_DIR), str(SETUP_DIR))
            setup_exe = SETUP_DIR / setup_exe.name
            if args.verify_setup:
                rc = verify_setup(setup_exe) or rc
            _log(f"\nOffline installer: {SETUP_DIR}")
            _log(f"Copy every {APP_NAME}-Setup-{args.version}* file in it to the target machine (same folder) "
                 f"and run {setup_exe.name}.")
        else:
            iso = make_iso(args.version)
            if args.verify_setup:
                rc = verify_iso(iso, args.version) or rc
            _log(f"\nOffline installer (one file): {iso}")
            _log(f"On the target machine: double-click {iso.name} (Windows mounts it as a drive), "
                 f"then run {setup_exe.name} on that drive.")
    else:
        _log("Copy the app folder to the target machine and run MemoTrainer.exe "
             "(MemoTrainer.exe --selfcheck to verify there).")
    sys.exit(rc)


if __name__ == "__main__":
    main()
