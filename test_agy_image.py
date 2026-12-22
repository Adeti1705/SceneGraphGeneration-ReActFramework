#!/usr/bin/env python3
"""
test_agy_image.py
-----------------
Step 0 standalone probe for cli_backend.py (AgyBackend) on macOS:
1. Checks that `agy` CLI is installed, authenticated, and starts in ACP mode.
2. Lists available models from `agy models`.
3. Sends a plain text test.
4. Sends 1 solid RED JPEG (no text in the image) and asks what color it is.
5. Sends 4 solid-color JPEGs (Red, Green, Blue, Yellow) to test multi-image support.

Usage:
  python test_agy_image.py
  python test_agy_image.py --model gemini-3.7-flash-high
  python test_agy_image.py --agy_path /path/to/agy
"""

import argparse
import base64
from io import BytesIO
import sys

from PIL import Image

from cli_backend import AgyBackend, default_agy_path


def solid_color_b64(rgb: tuple[int, int, int], size=(224, 224)) -> str:
    img = Image.new("RGB", size, color=rgb)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def main():
    p = argparse.ArgumentParser(description="Test cli_backend.py (agy ACP) text + image support on macOS.")
    p.add_argument("--agy_path", default=None, help="Optional explicit path to the `agy` binary.")
    p.add_argument("--model", default=None, help="Optional model slug (defaults to first available flash/pro model).")
    args = p.parse_args()

    agy_bin = args.agy_path or default_agy_path()
    print(f"Using agy binary: {agy_bin}")

    backend = AgyBackend(agy_path=agy_bin, transport="acp")
    try:
        ok = backend.start()
        if not ok:
            print(f"[FAIL] AgyBackend failed to start: {backend.last_error}")
            sys.exit(1)

        cat = backend.catalog()
        print(f"[OK] agy version: {backend.version}")
        print(f"[OK] Available models ({len(cat)}): {', '.join(sorted(cat.keys()))}")

        model = args.model
        if not model:
            for preferred in ("gemini-4-neon-medium", "gemini-4-neon-low", "gemini-4-hydrogen-medium"):
                if preferred in cat:
                    model = preferred
                    break
            model = model or sorted(cat)[0]
        print(f"\nTesting model: {model}")

        print("\n=== 1. Text-Only Test ===")
        res_txt = backend.generate(
            prompt='Reply with valid JSON only: {"status": "ok"}',
            model_id=model,
            timeout_secs=60,
        )
        print(f"  Reply ({res_txt['latency_ms']}ms): {res_txt['text']!r}")

        print("\n=== 2. Single-Image Test (solid RED image, no text) ===")
        red_b64 = solid_color_b64((220, 30, 30))
        res_img1 = backend.generate(
            prompt="What single solid color is this image? Reply with one word only.",
            model_id=model,
            images=[{"data": red_b64, "mimeType": "image/jpeg"}],
            timeout_secs=60,
        )
        print(f"  Reply ({res_img1['latency_ms']}ms, tokens={res_img1['usage']}): {res_img1['text']!r}")

        print("\n=== 3. Multi-Image Test (4 solid colors: Red, Green, Blue, Yellow) ===")
        imgs4 = [
            {"data": solid_color_b64((220, 30, 30)), "mimeType": "image/jpeg"},
            {"data": solid_color_b64((30, 200, 30)), "mimeType": "image/jpeg"},
            {"data": solid_color_b64((30, 80, 220)), "mimeType": "image/jpeg"},
            {"data": solid_color_b64((230, 220, 30)), "mimeType": "image/jpeg"},
        ]
        res_img4 = backend.generate(
            prompt="There are 4 solid-color images attached. List the 4 colors in order separated by commas.",
            model_id=model,
            images=imgs4,
            timeout_secs=60,
        )
        print(f"  Reply ({res_img4['latency_ms']}ms, tokens={res_img4['usage']}): {res_img4['text']!r}")

    finally:
        backend.shutdown()


if __name__ == "__main__":
    main()
