#!/usr/bin/env python3
"""
Download prebuilt Kokoro-82M CoreML models from Hugging Face.

These models were converted from the original Kokoro-82M checkpoint using
the conversion pipeline in this repo (see convert_kokoro82m_to_coreml.py
and COREML_CONVERSION_STATUS.md for the full story).

Usage:
    python scripts/download_models.py

This places the two required .mlpackage directories into ios/VoiceAssistant/
where the Xcode project expects them.
"""
from __future__ import annotations

import sys
from pathlib import Path

HF_REPO = "maxpar1/kokoro-82m-coreml"
TARGET_DIR = Path(__file__).resolve().parent.parent / "ios" / "VoiceAssistant"

REQUIRED_MODELS = [
    "kokoro_acoustic.mlpackage",
    "kokoro_decoder.mlpackage",
]


def main() -> int:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Missing dependency: huggingface_hub")
        print("Install with: pip install huggingface_hub")
        return 1

    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading CoreML models from {HF_REPO} → {TARGET_DIR}")
    snapshot_download(
        repo_id=HF_REPO,
        local_dir=str(TARGET_DIR),
        allow_patterns=[f"{name}/**" for name in REQUIRED_MODELS],
    )

    missing = [m for m in REQUIRED_MODELS if not (TARGET_DIR / m).exists()]
    if missing:
        print(f"ERROR: Expected models not downloaded: {missing}")
        return 1

    print("Done. Models are in place at:")
    for name in REQUIRED_MODELS:
        print(f"  {TARGET_DIR / name}")
    print()
    print("Next: open ios/VoiceAssistant.xcodeproj in Xcode, add the two")
    print(".mlpackage directories to the VoiceAssistant target if not already.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
