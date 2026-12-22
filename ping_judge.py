#!/usr/bin/env python3
"""
ping_judge.py
-------------
Health-check & multi-image limit probe for NVIDIA NIM (or OpenAI-compatible) endpoints.

Default targets:
  - Judge : nvidia/nemotron-3.5-decision-8b (text + JSON ping)
  - VLM 1 : qwen/qwen4-35b-a3b (text ping + image limit test: 1, 2, 4, 8, 16 images)
  - VLM 2 : google/gemma-4-31b-it (text ping + image limit test: 1, 2, 4, 8, 16 images)
  - VLM 3 : nvidia/nemotron-3.5-super-vl-120b-a12b (text ping + image limit test: 1, 2, 4, 8, 16 images)

Usage:
  python ping_judge.py
  python ping_judge.py --image_counts 1,2,4,8,12,16
"""

import argparse
import base64
from io import BytesIO
import json
import os
import sys
import time

from openai import OpenAI
from PIL import Image, ImageDraw
import requests


def get_api_key() -> str:
    api_key = (
        os.environ.get("NVIDIA_API_KEY")
        or os.environ.get("NVIDIA_NIM_API")
        or os.environ.get("NVIDIA_API_KEYS")
    )
    if api_key and "," in api_key:
        api_key = api_key.split(",")[0].strip()
    if not api_key:
        print("Error: NVIDIA_API_KEY (or NVIDIA_API_KEYS) environment variable is not set!")
        sys.exit(1)
    return api_key


def make_test_image_b64(idx: int, size=(224, 224)) -> str:
    colors = [(200, 60, 60), (60, 180, 60), (60, 80, 210), (210, 180, 50)]
    img = Image.new("RGB", size, color=colors[idx % len(colors)])
    draw = ImageDraw.Draw(img)
    draw.text((20, 20), f"Frame {idx + 1}", fill=(255, 255, 255))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def ping_systemone(api_base: str, api_key: str, model: str) -> bool:
    url = api_base.rstrip("/") + "/systemone"
    payload = {
        "model": model,
        "state": 'Ground-truth object label: "sofa". Predicted object label: "couch".',
        "questions": {
            "semantic_match": {
                "type": "noul",
                "instructions": "Do the ground-truth label and predicted label refer to the same or synonymous visual concept?",
                "criteria": {
                    "true": "Exact match, synonym, or close visual equivalent (e.g. sofa vs couch).",
                    "false": "Different or unrelated objects.",
                },
            }
        },
    }
    t0 = time.time()
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
            timeout=30,
        )
        elapsed = time.time() - t0
        if resp.status_code != 200:
            print(f"  [SYSTEMONE FAIL] ({elapsed:.2f}s) HTTP {resp.status_code} -> {resp.text[:300]}")
            return False
        print(f"  [SYSTEMONE OK] ({elapsed:.2f}s) -> {json.dumps(resp.json())[:300]}")
        return True
    except Exception as e:
        elapsed = time.time() - t0
        print(f"  [SYSTEMONE FAIL] ({elapsed:.2f}s) -> {type(e).__name__}: {e}")
        return False


def ping_text(client: OpenAI, model: str) -> bool:
    t0 = time.time()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": 'Reply with valid JSON: {"status": "ok"}'}],
            temperature=0.0,
            max_tokens=512,
        )
        elapsed = time.time() - t0
        msg = resp.choices[0].message
        reply = (msg.content or "").strip().replace("\n", " ")
        if not reply:
            reasoning = (getattr(msg, "reasoning_content", None) or "").strip().replace("\n", " ")
            reply = f"(empty content; reasoning={reasoning[:100]})"
        print(f"  [TEXT OK] ({elapsed:.2f}s) -> {reply[:140]}")
        return True
    except Exception as e:
        elapsed = time.time() - t0
        print(f"  [TEXT FAIL] ({elapsed:.2f}s) -> {type(e).__name__}: {e}")
        return False


def probe_image_limit(client: OpenAI, model: str, counts: list[int]) -> int:
    max_ok = 0
    for n in counts:
        content = [{"type": "text", "text": f"How many images were provided? Reply with just the number."}]
        for i in range(n):
            b64 = make_test_image_b64(i)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content}],
                temperature=0.0,
                max_tokens=32,
            )
            elapsed = time.time() - t0
            reply = (resp.choices[0].message.content or "").strip().replace("\n", " ")
            print(f"  [IMAGES={n:>2} OK]   ({elapsed:.2f}s) -> {reply[:80]}")
            max_ok = n
        except Exception as e:
            elapsed = time.time() - t0
            err_msg = str(e).replace("\n", " ")
            print(f"  [IMAGES={n:>2} FAIL] ({elapsed:.2f}s) -> {type(e).__name__}: {err_msg[:200]}")
            break
    return max_ok


def main():
    p = argparse.ArgumentParser(description="Ping NIM judge/VLM models and test multi-image limits.")
    p.add_argument("--api_base", default="https://integrate.api.nvidia.com/v1")
    p.add_argument("--judge", default="nvidia/nemotron-3.5-decision-8b")
    p.add_argument("--vlms", default="qwen/qwen4-35b-a3b,google/gemma-4-31b-it,nvidia/nemotron-3.5-super-vl-120b-a12b")
    p.add_argument("--image_counts", default="1,2,4,8,16")
    args = p.parse_args()

    api_key = get_api_key()
    client = OpenAI(base_url=args.api_base, api_key=api_key, timeout=45.0)
    counts = [int(x.strip()) for x in args.image_counts.split(",") if x.strip()]

    print(f"Endpoint: {args.api_base}\n")

    print(f"=== JUDGE: {args.judge} ===")
    if "decision" in args.judge.lower():
        ping_systemone(args.api_base, api_key, args.judge)
    else:
        ping_text(client, args.judge)

    for vlm in [m.strip() for m in args.vlms.split(",") if m.strip()]:
        print(f"\n=== VLM: {vlm} ===")
        if ping_text(client, vlm):
            max_imgs = probe_image_limit(client, vlm, counts)
            mode = "multi-image OK" if max_imgs >= 4 else ("single-image / contact-sheet needed" if max_imgs == 1 else f"max {max_imgs} images")
            print(f"  => Summary for {vlm}: max tested images = {max_imgs} ({mode})")


if __name__ == "__main__":
    main()
