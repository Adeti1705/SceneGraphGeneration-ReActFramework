# SceneGraphGeneration-ReActFramework

An agentic ReAct framework for **Open-Vocabulary Spatio-Temporal Video Scene Graph Generation (VidSGG)** built on top of the [VideoSeek](https://arxiv.org/abs/2603.20185) tool-guided seeking architecture.

Instead of uniformly sampling every frame of a video, the VLM agent actively inspects videos using a coarse-to-fine toolkit — `overview`, `skim`, `focus`, and `answer` — in **Pure ReAct** and **Entity-Anchored ReAct** modes, evaluated on **PVSG** (`vidor`, `epic_kitchen`, `ego4d`) and **SVG2test** (`VSPW`, `SA-V`).

---

## Repository Structure

```text
.
├── videoseek/                      # Core agent package (SceneGraphAgent, tools, core types)
├── config/                         # Model and prompt configuration (general.yaml, prompts.yaml)
├── evaluate_pvsg_benchmark.py      # Multi-key parallel benchmark runner (PVSG & SVG2test)
├── evaluate_scenegraph.py          # Single-video scene graph agent + strict/lenient evaluator
├── score_parallel.py               # Parallel LLM-judge lenient semantic scorer for saved runs
├── report_metrics.py               # Offline metrics & summary reporter (no API calls)
├── analyze_agent_trajectories.py   # Trajectory & temporal inspection diagnostics (coverage, redundancy, tool shares)
├── ping_judge.py                   # Health-check script to verify whether a judge model endpoint is alive
├── output/                         # Saved benchmark predictions, trajectories, and summaries
└── pyproject.toml                  # Package metadata and dependencies
```

---

## Setup & Installation

> **Note for macOS (Apple Silicon):** Use **Python 3.11** (not 3.12/3.13) and install `eva-decord` so the video decoder uses precompiled arm64 wheels.

1. **Install `ffmpeg`** (required for video processing):
   ```bash
   brew install ffmpeg
   ```

2. **Create and activate a Python 3.11 Conda environment:**
   ```bash
   conda create -n videoseek python=3.11 -y
   conda activate videoseek
   ```

3. **Install dependencies and the package:**
   ```bash
   # On macOS Apple Silicon, install the prebuilt decord wheel first:
   pip install eva-decord

   # Install the package in editable mode:
   pip install -e .
   ```

4. **Set API keys:**
   ```bash
   export NVIDIA_API_KEY="nvapi-your-key-here"
   # Optional: comma-separated keys for multi-worker parallel runs
   export NVIDIA_API_KEYS="nvapi-key1,nvapi-key2,nvapi-key3"
   ```

---

## Commands & Usage

### 1. Check Judge Model Availability (`ping_judge.py`)
Sends a quick test request to NVIDIA NIM to verify that the judge model endpoint is responsive and your API key works before launching a long scoring run.

```bash
python ping_judge.py
```

---

### 2. Run Benchmark with Strict Scoring (`evaluate_pvsg_benchmark.py`)
Runs the VLM agent across all videos in parallel, saves trajectories and predicted scene graphs, and computes **strict exact-match** object and temporal relation metrics (tIoU $\ge 0.1, 0.3, 0.5$) without invoking an LLM judge (`--no_lenient_semantic`). Automatically resumes and skips videos that already have `evaluation.json`.

* **PVSG Validation — Pure ReAct (Strict Scoring):**
  ```bash
  python evaluate_pvsg_benchmark.py \
    --dataset_root ./datasets \
    --gt_file "datasets/PVSG dataset.json" \
    --datasets "vidor,epic_kitchen,ego4d" \
    --split val \
    --output_dir output/pvsg_val_benchmark_pure_react \
    --model_name "openai/nvidia/nemotron-3.5-super-vl-120b-a12b" \
    --pure_react \
    --no_lenient_semantic
  ```

* **PVSG Validation — Pure ReAct + Entity Anchored (Strict Scoring):**
  Adds `--entity_anchored` so the agent grounds entities from the initial `overview` inventory before temporal exploration.
  ```bash
  python evaluate_pvsg_benchmark.py \
    --dataset_root ./datasets \
    --gt_file "datasets/PVSG dataset.json" \
    --datasets "vidor,epic_kitchen,ego4d" \
    --split val \
    --output_dir output/pvsg_val_benchmark_entity_anchored \
    --model_name "openai/nvidia/nemotron-3.5-super-vl-120b-a12b" \
    --pure_react --entity_anchored \
    --no_lenient_semantic
  ```

* **PVSG Train Split (for error analysis & harness development):**
  Use `--split train` (and optionally `--limit_per_dataset 50` for faster iteration).
  ```bash
  python evaluate_pvsg_benchmark.py \
    --dataset_root ./datasets \
    --gt_file "datasets/PVSG dataset.json" \
    --datasets "vidor" \
    --split train \
    --limit_per_dataset 50 \
    --output_dir output/pvsg_train_benchmark_pure_react \
    --model_name "openai/nvidia/nemotron-3.5-super-vl-120b-a12b" \
    --pure_react \
    --no_lenient_semantic
  ```

* **SVG2test Benchmark (Strict Scoring):**
  Uses `datasets/svg2test_gt.json` and `--datasets "svg2test"` (add `--entity_anchored` for the entity-anchored variant).
  ```bash
  python evaluate_pvsg_benchmark.py \
    --dataset_root ./datasets \
    --gt_file "datasets/svg2test_gt.json" \
    --datasets "svg2test" \
    --split val \
    --output_dir output/svg2test_val_benchmark_pure_react \
    --model_name "openai/nvidia/nemotron-3.5-super-vl-120b-a12b" \
    --pure_react \
    --no_lenient_semantic
  ```

---

### 3. Run Lenient Semantic Scoring (`score_parallel.py`)
Runs an LLM semantic judge in parallel over already-saved `scenegraph_raw.json` predictions to match open-vocabulary synonyms (e.g., `sofa` $\leftrightarrow$ `couch`, `holding` $\leftrightarrow$ `carrying`), caches semantic alignments to `semantic_alignment_cache.json`, and updates each video's `evaluation.json` + `batch_summary.json`.

* **PVSG Lenient Scoring:**
  ```bash
  python score_parallel.py \
    --pred_dir output/pvsg_val_benchmark_pure_react \
    --gt_file "datasets/PVSG dataset.json" \
    --judge_model_name "openai/meta/llama-3.3-70b-instruct"
  ```

* **SVG2test Lenient Scoring:**
  ```bash
  python score_parallel.py \
    --pred_dir output/svg2test_val_benchmark_pure_react/svg2test \
    --gt_file "datasets/svg2test_gt.json" \
    --dataset_name svg2test \
    --judge_model_name "openai/meta/llama-3.3-70b-instruct"
  ```
  *(Pass `--no_resume` to force re-scoring videos that already have lenient results.)*

---

### 4. View Evaluation Metrics & Results (`report_metrics.py`)
Reads saved predictions and evaluation files **offline (zero API calls)** and prints macro-averaged Object & Relation Precision/Recall across tIoU thresholds (`0.1, 0.3, 0.5`) for both strict and lenient scoring, optionally saving a JSON report.

* **Report Strict + Lenient Metrics (PVSG VidOR split example):**
  ```bash
  python report_metrics.py \
    --pred_dir output/pvsg_val_benchmark_pure_react/vidor \
    --gt_file "datasets/PVSG dataset.json" \
    --dataset_name vidor \
    --split val \
    --output_json output/pvsg_val_benchmark_pure_react/metrics_report.json
  ```

* **Report Strict Metrics Only:**
  Add `--strict_only` to inspect strict scores before running the lenient judge.
  ```bash
  python report_metrics.py \
    --pred_dir output/pvsg_val_benchmark_pure_react/vidor \
    --gt_file "datasets/PVSG dataset.json" \
    --dataset_name vidor \
    --split val \
    --strict_only
  ```

* **Report SVG2test Metrics:**
  ```bash
  python report_metrics.py \
    --pred_dir output/svg2test_val_benchmark_pure_react/svg2test \
    --gt_file "datasets/svg2test_gt.json" \
    --dataset_name svg2test \
    --split val
  ```

---

### 5. Analyze Agent Trajectories & Tool Usage (`analyze_agent_trajectories.py`)
Parses `trajectory.json` files offline to compute macro-averaged execution and temporal inspection diagnostics: total calls, per-tool counts & step shares (`overview`, `skim`, `focus`), mean `skim` span, union temporal `Coverage%`, `Redundancy%`, and inspection density (`Calls/Min`).

* **Overall Comparison Table Across Runs:**
  ```bash
  python analyze_agent_trajectories.py \
    --pred_dirs \
      output/pvsg_val_benchmark_pure_react \
      output/pvsg_val_benchmark_entity_anchored \
      output/svg2test_val_benchmark_pure_react \
      output/svg2test_val_benchmark_pure_react_entity_anchored
  ```

* **Per-Split Breakdown (VidOR, Epic-Kitchens, Ego4D, VSPW, SA-V):**
  ```bash
  python analyze_agent_trajectories.py \
    --by_split \
    --pred_dirs \
      output/pvsg_val_benchmark_pure_react \
      output/pvsg_val_benchmark_entity_anchored \
      output/svg2test_val_benchmark_pure_react \
      output/svg2test_val_benchmark_pure_react_entity_anchored
  ```

---

## Saved Output Structure

Each evaluated video inside `output/<run_name>/<dataset>/<video_id>/` contains:

* `trajectory.json` — full step-by-step ReAct reasoning trace (thoughts, tool calls, and observations)
* `scenegraph.json` & `scenegraph_raw.json` — predicted objects and timestamped relations
* `evaluation.json` — per-video strict (and lenient, once scored) precision & recall at tIoU `0.1 / 0.3 / 0.5`
* `relation_diagnostics.json` — detailed breakdown of matched vs. missed/unmatched relations for error analysis

---

## Acknowledgement

Built on top of the [VideoSeek](https://arxiv.org/abs/2603.20185) video agent architecture (Lin et al., 2026).
