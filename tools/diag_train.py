"""Train a MemoTrainer model headless, exactly like app/training_manager.TrainingWorker,
to compare the exe with the venv (or one machine with another) on the same config.

Overrides: --epochs (default 2) and Workers=0 (the exe always uses 0), so runs are comparable.

venv (project root):  venv\Scripts\python.exe tools\diag_train.py --config Configs\X\Y.yaml --tag venv
exe (install folder): MemoTrainer.exe --run-script tools\diag_train.py --config Configs\X\Y.yaml --tag exe
                      -> output in tools\diag_train.log, run folder in TrainResult\DIAG_<tag>_<time>
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root / install folder


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="FlashInternImageMask2Former")
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--project", default=os.path.join(ROOT, "TrainResult"))
    ap.add_argument("--tag", default="exe" if getattr(sys, "frozen", False) else "venv")
    a = ap.parse_args()
    a.config = os.path.abspath(a.config)
    a.project = os.path.abspath(a.project)

    frozen = getattr(sys, "frozen", False)
    if not frozen:  # mimic `python main.py` from the project root
        sys.path.insert(0, ROOT)
        os.chdir(ROOT)
        sys.argv[0] = os.path.join(ROOT, "main.py")

    import importlib
    from enum import Enum
    import torch
    print(f"frozen={frozen} exe={sys.executable}", flush=True)
    print(f"torch {torch.__version__} cuda {torch.version.cuda} "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA'}", flush=True)

    from app.constants import MODEL_INFO
    from app.config_io import load_config_file
    info = MODEL_INFO[a.model]
    cfg_cls = getattr(importlib.import_module(info["config_module"]), info["config_class"])
    model_cls = getattr(importlib.import_module(info["model_module"]), info["model_class"])
    arch_enum_cls = None
    if info.get("arch_enum_module") and info.get("arch_enum_class"):
        arch_enum_cls = getattr(importlib.import_module(info["arch_enum_module"]), info["arch_enum_class"], None)

    cfg = cfg_cls()
    for k, v in info.get("fixed_fields", {}).items():
        setattr(cfg, k, v)
    data = load_config_file(a.config)
    data.update(Epochs=a.epochs, Workers=0, Project=a.project, ProcessName=f"DIAG_{a.tag}")
    for key, val in data.items():
        if not hasattr(cfg, key) or key.startswith("_"):
            continue
        current = getattr(cfg, key)
        if isinstance(current, Enum) or key == "Architecture":
            enum_cls = arch_enum_cls if key == "Architecture" else type(current)
            if isinstance(val, str):
                try:
                    val = enum_cls[val]
                except (KeyError, TypeError):
                    pass
            elif isinstance(val, int):
                try:
                    val = enum_cls(val)
                except (ValueError, TypeError):
                    pass
        elif isinstance(current, tuple) and isinstance(val, list):
            val = tuple(val)
        setattr(cfg, key, val)

    model = model_cls()
    model.cfg = cfg
    t0 = time.time()
    model.Train(callbacks=lambda level, msg: print(f"[{level}] {msg}", flush=True))
    while getattr(model, "IsTraining", False):
        time.sleep(1)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
