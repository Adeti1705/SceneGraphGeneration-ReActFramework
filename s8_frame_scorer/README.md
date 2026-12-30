# S8: the learned frame scorer

Plan and reasons: `notes/harness_plan_v2/S8_frame_scorer_data_and_features.pdf` (svg2-implementation repo) and `docs/HARNESS_V2_PLAN.md` (part "Version 5").

**What we train.** The *frame scorer*: a small model (about 0.3M weights).

- **Input:** numbers describing each second of a video:
  - what is in the picture (CLIP);
  - motion (optical flow);
  - objects, people and hands (OWLv2);
  - shot cuts and position in the video.
- **Output:** three scores for each second:
  - `boundary`: a relation starts or ends here;
  - `short`: a short relation is happening;
  - `active`: an action is happening.
- **How the agent uses it.** Version 5 reads the scores as files (`--frame_select scores --frame_scores_dir DIR`). It puts half its photos evenly and the rest around the strongest boundaries: one photo 0.5 s before and one 0.5 s after each.
- **Frozen, not trained:** CLIP, RAFT, OWLv2 and the agent's model.
- **What Aditi gets:** the score files (one JSON per video), not only the weights.

## Which videos do what (no video in two roles)

| Role | Videos | Used for |
|---|---|---|
| **train** (`s8_train`) | PVSG train minus dev80, minus 4 Ego4D clips from a recording that also has a dev80 / val clip, minus 20 EPIC clips of people in dev80 / val (234 on the real ids); VidOR train minus PVSG videos minus 300 (about 6,400); VidVRD 700 of 800 train; EPIC-KITCHENS-100 train minus PVSG's 55 EPIC videos and every video of the 17 people of dev80 / PVSG val; SVG2 20K subset minus SVG2test (only if it helps) | training the frame scorer |
| **tune** | dev80 (80); VidOR 300 (agent: fixed 40); VidVRD 100 (agent: fixed 40); SVG2 500 (S8 only) | every choice: features, stages, early stopping; Aditi's agent runs |
| **test** | PVSG val (62; clean 58); VidOR val minus PVSG (agent: fixed 200); VidVRD test (200); SVG2test (100) | once, at the very end |

### Overlap is checked by the original source, not only by file name

| Dataset | Source unit | Rule |
|---|---|---|
| PVSG / VidOR | the VidOR video (`FFFF_VVVV` = `FFFF/VVVV`) | PVSG's VidOR videos are removed from VidOR training, tuning and test, before the tuning slice is drawn |
| PVSG Ego4D | the Ego4D **recording** (`<uuid>_<n>` -> `<uuid>`, or `--ego4d_recordings`) | On the real ids, 6 recordings have clips in two PVSG roles. A training clip of a dev80/val recording is removed (4). dev80 and val stay as they are: they are frozen and earlier runs used them. Their clips that share a recording (4 + 4) are marked `clean=0`, so results are also given on the clean subsets (`pvsg.test_clean`: 58 of 62). S8's early stopping only uses clean tuning clips |
| PVSG EPIC, EPIC-100 | the **person** (same kitchen) | no training video of a person who is in dev80 or PVSG val (EPIC-100: removed; PVSG train: 20 removed) |
| SVG2 | the **original source video** (`source_id` / `sav_id`, or `sav_NNNNNN` in the name) | every SVG2 clip of an SVG2test source is removed before the training and tuning subsets are drawn. The subsets are drawn by source video, so the clips of one source never land in both training and tuning |
| all | near-duplicate CLIP photos (`dedup.py`) | the training / tuning copy is removed, never a test copy (a dev80 copy is only marked `clean=0`) |

The rules are in code (`build_splits.py`, rules R1-R7 and R1b). Every row of `manifest_final.csv` has its `recording` (source unit) and `clean` columns.

### Frozen before any tuning

`freeze.py` writes `splits/frozen.json`:

- the sha256 of `manifest_final.csv`;
- the split seed and the training seed;
- the counts, and every evaluation subset (dev80, tune40, test200, the clean subsets, ...).

After that:

- `build_splits.py` and `dedup.py` refuse to write there;
- `labels.py`, `train.py`, `evaluate.py`, `export_scores.py` and the agent's converter refuse any other manifest.

Subsets are drawn with a stable hash per video id, so a small change in a download does not reshuffle them.

## Steps (all in `run_s8.sh`)

| Step | Command | What it does | Time |
|---|---|---|---|
| 0 | `gpus` | which of GPUS (default 1 3 4 6) are free; a busy card is never used | seconds |
| 1 | `test` | the whole chain on fake videos (CPU, no downloads) | 1 min |
| 2 | `splits dedup freeze labels` | roles, near-duplicates (1 GPU), FREEZE, relations in seconds | ~1-2 h (dedup) |
| 3 | `phase0` | PVSG only, 1 GPU: features, 2 stages, shuffled and position-only checks, photo tests on dev80 | ~1-2 h |
| 4 | `features` | all features, one shard per free GPU, in the background (`status` shows progress) | ~half a day on 4 RTX 2080 Ti |
| 5 | `train` | staged training (below) | minutes per stage |
| 6 | `checks` | shuffled labels, position only, one feature group out, one dataset out | ~1 h |
| 6b | `transfer` | cross-dataset generalisation: each dataset alone and all but one, judged on every tuning set (a matrix) | ~1 h |
| 7 | `evaluate` | AP and photo tests (M1-M4) of every stage on the tuning videos | minutes |
| 8 | `export` | score files of the chosen stage for the tuning and test videos | minutes |
| 9 | `test_eval` | the same tests on the test videos, ONCE at the end | minutes |

### Staged training (`train.py`)

The order starts from VidOR:

`vidor:50, vidor:100, pvsg:50, pvsg:100, epic:50, epic:100, vidvrd:50, vidvrd:100`, and `svg2:50, svg2:100` only if they help.

- "ds:P" adds the first P% of that dataset, in a fixed seeded order (so 50% is inside 100%).
- **Every stage keeps all the data before it.** It is trained from scratch on all of it.
- **Dataset-balanced:**
  - each batch takes windows from every dataset equally often, whatever its size, so SVG2's 20K machine-labelled clips, VidOR's 6,400 videos and EPIC's long videos cannot drown the others;
  - the feature normalisation and the positive-class weights are the mean over datasets, not over seconds;
  - `--dataset_weights svg2=0.5` gives a dataset a smaller share (for example the machine labels).
- **Weights are saved at every stage** (`models/stage_NN_<name>/model.pt` + `metrics.json`). `models/stages.md` is the learning curve on the tuning videos.
- The stage that goes to Aditi is chosen on the **tuning** videos (`evaluate`): photo coverage and best-case time overlap, mainly on dev80.
- SVG2 is kept only if it improves the human-labelled tuning sets (dev80, VidOR, VidVRD), not its own machine labels.

### Checks: does it really learn?

| Check | How | Passes when |
|---|---|---|
| L1 beats simple rules | AP vs uniform, the change score and a position-only model | clearly higher (95% interval) |
| L2 not cheating | labels shuffled between videos | falls towards chance |
| L3 more data helps | the stages (50% -> 100%, more datasets) | the tuning scores rise |
| L4 which features matter | drop group A / B / C / D | shows where the signal is |
| L5 carries over | one dataset left out (`without_X`), judged on its tuning videos; early stopping never sees that dataset | stays above the simple rules |
| L6 unseen sources | each dataset alone (`only_X`), judged on all the others (`transfer`: a train x judge matrix) | stays above the simple rules |

### Dataset-specific or transferable?

**S8 is meant to be one transferable scorer.** The agent runs on PVSG, VidOR and VidVRD, and the final test includes sources it never trained on (VidVRD test, SVG2test). So:

- the dataset name and camera type are never given to the model;
- one model is trained on all datasets;
- the `transfer` matrix checks that this works.

If on some dataset its own model (`only_X`) beats the combined model clearly (beyond the 95% interval, on that dataset's tuning videos), we report it. The fallback is then a per-dataset fine-tune for that dataset; it is not built yet.

### Photo tests (`evaluate.py`, exactly the agent's photo planner)

| Measure | What it says |
|---|---|
| M1 coverage | share of relations with at least one photo inside (all / short / long) |
| M2 bracketing | median seconds from each start and end to the nearest photo |
| M3 best-case time overlap | span from the first to the last photo inside the relation (exact photos, no padding) -> share with tIoU >= 0.3 / 0.5 / 0.7 |
| M4 | M3 for short relations only |

## Setup on research2 (once)

Everything stays in `/media/nas_mount/kanupriya`. Do not run `conda init` on the server, and never touch other people's jobs.

```bash
cd /media/nas_mount/kanupriya
git clone -b claude/harness-v5 https://github.com/Adeti1705/SceneGraphGeneration-ReActFramework.git sgg
cd sgg
python3 -m venv /media/nas_mount/kanupriya/envs/s8
source /media/nas_mount/kanupriya/envs/s8/bin/activate
nvidia-smi | head -4     # read "CUDA Version" (top right)
# CUDA Version 12.1 or higher:
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
# (11.8 to 12.0: use .../whl/cu118 instead)
pip install "transformers>=4.40,<5" open_clip_torch opencv-python-headless pillow numpy scipy
bash s8_frame_scorer/run_s8.sh test     # must end with ALL S8 TESTS PASSED
```

Data layout (change `DATA`, `PVSG`, `WORK` at the top of `run_s8.sh`, or set them before the command):

```
$PVSG = Aditi's datasets folder: "PVSG dataset.json", vidor/videos, epic_kitchen/videos, ego4d/videos
$DATA/vidor/annotation/{training,validation}/FFFF/VVVV.json     $DATA/vidor/video/FFFF/VVVV.mp4
$DATA/vidvrd/annotations/{train,test}/<id>.json                 $DATA/vidvrd/videos/<id>.mp4
$DATA/epic-kitchens-100-annotations/EPIC_100_train.csv (+ EPIC_100_video_info.csv)
$DATA/EPIC-KITCHENS/PXX/videos/PXX_YY.MP4
$DATA/svg2/train_index.csv, labels.jsonl, videos/   (optional)
```

The SVG2 labels must be converted once to the JSON-lines format described in `labels.py`. The SVG2 release format is not checked here.

## Files

| File | Does |
|---|---|
| `build_splits.py`, `dedup.py` | roles of every video, source-level overlap rules, near-duplicates |
| `freeze.py` | freezes the split and every evaluation subset before tuning |
| `labels.py` | relations of every video in seconds; per-second targets |
| `features.py` | per-second features, sharded, resumable |
| `scorer.py` | the model, data loading, AP |
| `train.py` | staged training, saves per stage; checks via `--variant` |
| `evaluate.py` | AP and photo tests M1-M4 |
| `export_scores.py` | score files for the agent |
| `tests/` | `test_splits.py` (splits, fake ids), `test_s8.py` (whole chain, fake videos) |
