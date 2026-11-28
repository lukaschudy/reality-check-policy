"""Pre-flight offline /weights verification so no broken submission burns cooldown."""

from __future__ import annotations

import json
import os
from pathlib import Path

WEIGHT_EXTENSIONS = {".safetensors", ".bin", ".pt", ".pth", ".onnx", ".engine"}
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def verify_offline_weights(
    weights_dir: str | Path,
    *,
    require_offline_env: bool = False,
    max_size_gb: float = 107.4,
) -> list[str]:
    """Return list of blocking issues (empty list == safe to submit)."""
    errors: list[str] = []
    root = Path(weights_dir)

    if require_offline_env and os.environ.get("HF_HUB_OFFLINE") != "1":
        errors.append("HF_HUB_OFFLINE is not set to '1'")

    if not root.exists() or not root.is_dir():
        return [f"weights_dir does not exist: {root}"]

    weight_files = [
        p for p in root.rglob("*") if p.is_file() and p.suffix in WEIGHT_EXTENSIONS
    ]
    if not weight_files:
        errors.append(f"no weight files ({sorted(WEIGHT_EXTENSIONS)}) found under {root}")

    total_bytes = 0
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        total_bytes += p.stat().st_size
        # Catch Git-LFS pointer stubs masquerading as weights
        if p.suffix in WEIGHT_EXTENSIONS and p.stat().st_size < 1024:
            head = p.read_bytes()[:64]
            if head.startswith(LFS_POINTER_PREFIX):
                errors.append(f"Git-LFS pointer stub (not real weights): {p.name}")

        # Catch config files referencing external Hub repos that will fail offline
        if p.name.endswith(".json") and p.stat().st_size < 2_000_000:
            try:
                raw = p.read_text(encoding="utf-8")
                data = json.loads(raw)
                if isinstance(data, dict):
                    for key in ("pretrained_path", "base_model_name_or_path"):
                        val = data.get(key)
                        if isinstance(val, str) and "/" in val and not Path(val).exists():
                            if not (root / val).exists():
                                errors.append(
                                    f"{p.name} references external repo '{val}' in '{key}' "
                                    "(must be bundled inside single offline /weights repo)"
                                )
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass

    total_gb = total_bytes / (1024**3)
    if total_gb > max_size_gb:
        errors.append(f"weights size {total_gb:.2f} GB exceeds limit {max_size_gb:.1f} GB")

    return errors
