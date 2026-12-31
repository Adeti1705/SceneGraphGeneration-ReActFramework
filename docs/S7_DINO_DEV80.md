# S7 DINOv2 on dev80

Run from this branch's worktree. Use the existing VideoSeek Python environment with decord, NumPy and AGY configured. Default data location is ../videoseek/datasets or ./datasets. Override with S7_DATA. The runner requires PVSG dev80.json and checks all 80 IDs against tools/harness/dev80_videos.json. No images, model weights, scores or secrets are committed.

## Initial setup

```bash
conda activate videoseek
python -m venv .s7/kcli
.s7/kcli/bin/python -m pip install kaggle==2.2.6
.s7/kcli/bin/kaggle auth login
.s7/kcli/bin/kaggle datasets list --mine --page-size 1
export KAGGLE_USER=your_kaggle_username
bash scripts/s7_dev80.sh prepare
bash scripts/s7_dev80.sh metadata
```

Skip installation and login if already configured. The CLI uses its own environment. Do not activate it for the agent. The prepare step decodes local videos in order, resizes the full frame to 224×224 and saves one RGB sample per second in .s7/input. It skips completed inputs on restart. Metadata is local only.

## Kaggle GPU job

Only proceed if your source data terms allow private processing on Kaggle. The following uploads the resized RGB samples with video IDs and timestamps as a private dataset, pushes a private internet-enabled Python kernel, requests T4 ×2, waits for completion and downloads the resulting JSON files. It uses your Kaggle GPU quota. The script downloads facebook/dinov2-small via Hugging Face. It uses one model per available GPU, at most two. All dataset annotations, AGY access and full videos stay local. Remote data persists until removed from your account.

```bash
bash scripts/s7_dev80.sh gpu
```

The CLI must have GPU/internet access. If interrupted, check the job before repeating. The dataset creation is a one-time step. After creation use submit to run the extractor, or fetch to wait for an existing job and retrieve outputs without another submission.

```bash
.s7/kcli/bin/kaggle datasets status "$KAGGLE_USER/videoseek-dev80-rgb"
.s7/kcli/bin/kaggle kernels status "$KAGGLE_USER/videoseek-dev80-dino"
bash scripts/s7_dev80.sh fetch
bash scripts/s7_dev80.sh check
```

Check validates maps against video IDs, frame counts, time grids and finite, nonnegative scores. It measures pooled eight-frame overview coverage only, not skim, graph recall or precision.

## Local AGY evaluation

Run dino8 for the requested experiment. The other two commands are optional for an equal-budget comparison and use another 80 videos of AGY calls for the control. Rerun the same arm after quota resets to resume. Keep the maps fixed across resumes. Move the old run folder aside before changing model settings or maps.

```bash
bash scripts/s7_dev80.sh dino8
bash scripts/s7_dev80.sh uniform8
bash scripts/s7_dev80.sh compare
```

Results live under output/dev5/s7_dino8 and output/dev5/s7_uniform8. Comparison reports are under .s7/comparison. Both use V5 base and V5 prompts with the original AGY agent and judge, one worker. The per-call budget is eight distinct frames or all available frames for very short windows. AGY may select different numbers of tool calls per video.

## Frozen sampling policy

1. For each normalized DINOv2 patch token, take cosine distance from its temporal neighbours and average the two distances (one at the edges).
2. Subtract the median change across patches and clip below zero. Pool by softmax-weighted average with temperature 0.1. This heuristic reduces common motion and can also suppress broad scene changes. The 1 Hz scan can miss sub-second actions.
3. Interpolate the activity curve to actual video frame timestamps within the requested window. Normalize the window scores to sum to one. Mix with a uniform distribution using 65% uniform for overview or 25% for skim. A flat zero map gets uniform probability.
4. Draw without replacement using a reproducible seed derived from 42, video ID, tool and frame bounds. Sort chronologically. Repeated identical requests return identical frames. No novelty suppression, cross-call memory, S8 model or explicit peak thresholds in this first experiment. Focus stays evenly spaced.

Smoke test with no AGY calls using `LITELLM_LOCAL_MODEL_COST_MAP=True python -m tests.test_harness_smoke`.
