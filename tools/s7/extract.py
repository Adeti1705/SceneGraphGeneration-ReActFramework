"""Self-contained Kaggle GPU script. Writes only activity maps and model metadata."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MODEL = "facebook/dinov2-small"
TAU = 0.1


def activity(patches):
    """Unit-normalized patch vectors [seconds, patches, channels]."""
    if len(patches) == 1:
        return np.zeros(1)
    change = np.clip(1 - np.einsum("tpc,tpc->tp", patches[1:], patches[:-1]), 0, 2)
    delta = (change[[0, *range(len(change))]] + change[[*range(len(change)), -1]]) / 2
    local = np.maximum(delta - np.median(delta, axis=1, keepdims=True), 0)
    weights = np.exp((local - local.max(axis=1, keepdims=True)) / TAU)
    return (weights * local).sum(axis=1) / weights.sum(axis=1)


def extract(files, model, device):
    import torch
    import torch.nn.functional as F

    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    with torch.inference_mode():
        for path in files:
            with np.load(path, allow_pickle=False) as data:
                rgb = data["rgb"]
                times = data["times"].tolist()
                frames = int(data["frames"])
            features = []
            cls_tokens = []
            for offset in range(0, len(rgb), 32):
                x = torch.from_numpy(rgb[offset:offset+32]).to(device).permute(0, 3, 1, 2)
                with torch.autocast("cuda", dtype=torch.float16):
                    tokens = model(pixel_values=(x.float() / 255 - mean) / std).last_hidden_state
                cls_tokens.append(F.normalize(tokens[:, 0].float(), dim=-1).cpu().numpy().astype(np.float16))
                features.append(F.normalize(tokens[:, 1:].float(), dim=-1).cpu().numpy())
            scores = activity(np.concatenate(features))
            cls_arr = np.concatenate(cls_tokens, axis=0)
            result = dict(video_id=path.stem, frames=frames, times=times, score=scores.tolist(),
                          source=MODEL, tau=TAU, cls_dim=int(cls_arr.shape[-1]),
                          revision=getattr(model.config, "_commit_hash", None))
            Path("/kaggle/working", path.stem + ".json").write_text(json.dumps(result, allow_nan=False))
            np.savez_compressed(Path("/kaggle/working", path.stem + ".cls.npz"), cls=cls_arr)
            print(device, path.stem, len(times), f"cls={cls_arr.shape}", flush=True)


def main():
    import torch
    from transformers import Dinov2Model

    files = sorted(Path("/kaggle/input").rglob("*.npz"), key=lambda p: -p.stat().st_size)
    if len(files) != 80 or len({p.stem for p in files}) != 80:
        raise RuntimeError(f"Expected exactly 80 unique clips, got {len(files)}")
    count = min(2, torch.cuda.device_count())
    if not count:
        raise RuntimeError("Select a GPU accelerator on Kaggle")
    models = [Dinov2Model.from_pretrained(MODEL).eval().to(f"cuda:{i}") for i in range(count)]
    with ThreadPoolExecutor(max_workers=count) as pool:
        jobs = [pool.submit(extract, files[i::count], models[i], f"cuda:{i}") for i in range(count)]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
