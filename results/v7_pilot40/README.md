# Version 7 pilot: results and every step

Version 7 is the informed agent: code measures the change in the video (change map), keeps a notebook of what every frame showed and counts the budget; the agent, in ONE call per look, sees the frames and decides the next look; code builds the scene graph from the notebook (docs/HARNESS_RUNBOOK.md, part "Version 7").

- run folder: `output/dev7/v7`; code: `0624e386d750405c8128c8657c317e6cef4853e0` (dirty: False); model: agy/gemini-4-hydrogen-low
- looks per video: 4; frame budget: auto; at most 32 frames per look
- videos: 40 (list: `scripts/v7_pilot40.txt`)

## Totals (per-video averages, lenient words, tIoU 0.5)

| Run | Videos | Recall | Precision | Model calls | Frames |
|---|---|---|---|---|---|
| version 7 | 40 | 36.4 | 25.2 | 2.83 | 38.1 |
| reference (output/dev5/base) | 40 | 26.9 | 16.8 | - | - |

## Comparison (tools/harness/compare_runs.py, the version 5 rule)

| run | videos | action_P@0.5 | action_R@0.5 | action_F1@0.5 | action_F1_diff | spatial_R@0.5 | spatial_R_diff | spatial_P@0.5 | F1 | F1_diff | flips | wrong_guesses | wrong_guesses_diff | written | lenient_R@0.5 | lenient_diff | strict_R@0.5 | strict_diff | lenient_precision | precision_diff_lenient | strict_precision | precision_diff_strict | model_calls | extra_calls | frames | focus | focus_checks | seen_removed | decision | why |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 40 | 24.1 | 17.5 | 20.3 |  | 33.5 |  | 10.8 | 19.9 |  |  | 16.1 |  | 19.4 | 26.9 |  | 18.7 |  | 16.8 |  | 11.3 |  | 8.75 |  | 26.75 | 0.07 | 0.0 | 1.12 | reference |  |
| v7 | 40 | 25.2 | 32.3 | 28.3 | +8.0 [+2.1, +13.6] | 37.5 | +4.0 [-1.8, +10.3] | 17.5 | 29.0 | +9.1 [+5.4, +12.6] | +76 / -23 (p=8.5e-08) | 14.4 | -1.6 [-4.2, +1.0] | 19.1 | 36.4 | +9.5 [+5.0, +14.2] | 27.0 | +8.3 [+4.3, +12.3] | 25.2 | +8.3 [+4.6, +11.9] | 18.7 | +7.4 [+4.6, +10.1] | 2.83 | -5.92 | 38.08 | 0.0 | 0.0 | 0.0 | KEEP |  |

Diffs are paired over the same videos, 95% bootstrap interval. KEEP (rule v5) = action F1 @0.5 up with its interval above 0, more relations became right than wrong beyond luck (p < 0.05), spatial recall @0.5 not lower, at most +2 calls per video, or >= 1 point per extra call.

Action / spatial split at every tIoU (lenient labels, totals over the videos):

| run | action P/R/F1 @0.1 | action P/R/F1 @0.3 | action P/R/F1 @0.5 | spatial R (P) @0.1 | spatial R (P) @0.3 | spatial R (P) @0.5 |
|---|---|---|---|---|---|---|
| base | 43.8/32.0/37.0 | 37.9/27.6/32.0 | 24.1/17.5/20.3 | 48.9 (16.1) | 44.9 (14.7) | 33.5 (10.8) |
| v7 | 46.0/58.2/51.4 | 36.2/45.5/40.3 | 25.2/32.3/28.3 | 47.7 (22.2) | 43.2 (19.7) | 37.5 (17.5) |


## Every video (16 with the full record: click the name for every step: change map, each look with its questions, what the agent saw in each frame, each notebook, the graph, the score)

| Source | Video | Length (s) | Looks | Frames | Calls | V7 recall | V7 precision | Reference recall | Finish |
|---|---|---|---|---|---|---|---|---|---|
| vidor | [0018_3057666738](videos/vidor/0018_3057666738/steps.md) | 90.0 | 4 | 52 | 4 | 43.8 | 43.8 | 43.8 | agent answered |
| vidor | 0052_3159914409 (scores only) | 42.6 | 4 | 33 | 4 | 60.0 | 54.5 | 50.0 | agent answered |
| vidor | 0059_6883644517 (scores only) | 36.0 | 2 | 22 | 2 | 27.3 | 20.0 | 18.2 | agent answered |
| vidor | [0078_4964516093](videos/vidor/0078_4964516093/steps.md) | 54.8 | 2 | 23 | 2 | 62.5 | 31.2 | 37.5 | agent answered |
| vidor | 1005_4247712487 (scores only) | 67.2 | 3 | 23 | 3 | 17.6 | 23.1 | 17.6 | agent answered |
| vidor | 1006_4323033143 (scores only) | 19.0 | 1 | 6 | 1 | 50.0 | 40.0 | 50.0 | agent answered |
| vidor | [1008_8843452460](videos/vidor/1008_8843452460/steps.md) | 37.6 | 2 | 25 | 2 | 40.0 | 28.6 | 40.0 | agent answered |
| vidor | [1011_8212773822](videos/vidor/1011_8212773822/steps.md) | 61.0 | 2 | 25 | 2 | 50.0 | 29.4 | 60.0 | agent answered |
| vidor | 1014_7980911107 (scores only) | 43.6 | 2 | 22 | 2 | 27.3 | 15.8 | 36.4 | agent answered |
| vidor | [1019_6076181626](videos/vidor/1019_6076181626/steps.md) | 46.4 | 2 | 19 | 2 | 40.0 | 25.0 | 40.0 | agent answered |
| vidor | 1021_8019115246 (scores only) | 36.8 | 4 | 32 | 4 | 28.6 | 28.6 | 42.9 | agent answered |
| vidor | 1023_4664554429 (scores only) | 40.0 | 2 | 22 | 2 | 57.1 | 33.3 | 28.6 | agent answered |
| vidor | [1024_3915869562](videos/vidor/1024_3915869562/steps.md) | 39.6 | 3 | 24 | 3 | 36.4 | 36.4 | 27.3 | agent answered |
| vidor | 1027_7054879809 (scores only) | 90.0 | 2 | 35 | 2 | 21.4 | 18.8 | 28.6 | agent answered |
| vidor | 1103_6593447729 (scores only) | 73.6 | 3 | 32 | 3 | 30.8 | 33.3 | 15.4 | agent answered |
| vidor | [1120_7471812372](videos/vidor/1120_7471812372/steps.md) | 57.2 | 3 | 35 | 3 | 14.3 | 11.1 | 28.6 | agent answered |
| vidor | 1130_3863283218 (scores only) | 56.6 | 3 | 26 | 3 | 45.5 | 25.0 | 36.4 | agent answered |
| vidor | [1155_5810255954](videos/vidor/1155_5810255954/steps.md) | 86.6 | 4 | 51 | 4 | 66.7 | 57.1 | 33.3 | agent answered |
| vidor | [1162_8177922734](videos/vidor/1162_8177922734/steps.md) | 19.0 | 2 | 18 | 2 | 42.9 | 33.3 | 42.9 | agent answered |
| vidor | 1201_8448503290 (scores only) | 85.2 | 2 | 28 | 2 | 66.7 | 33.3 | 66.7 | agent answered |
| epic_kitchen | P01_10 (scores only) | 139.0 | 2 | 44 | 2 | 26.3 | 11.9 | 26.3 | agent answered |
| epic_kitchen | [P04_07](videos/epic_kitchen/P04_07/steps.md) | 123.0 | 4 | 65 | 4 | 19.0 | 12.9 | 0.0 | agent answered |
| epic_kitchen | P04_33 (scores only) | 184.2 | 4 | 72 | 4 | 21.4 | 6.2 | 0.0 | agent answered |
| epic_kitchen | P08_14 (scores only) | 152.0 | 4 | 72 | 4 | 11.1 | 2.7 | 11.1 | agent answered |
| epic_kitchen | [P11_23](videos/epic_kitchen/P11_23/steps.md) | 62.8 | 2 | 31 | 2 | 22.2 | 7.4 | 0.0 | agent answered |
| epic_kitchen | P13_06 (scores only) | 111.4 | 3 | 47 | 3 | 28.6 | 12.9 | 0.0 | agent answered |
| epic_kitchen | P15_01 (scores only) | 46.8 | 2 | 26 | 2 | 43.8 | 38.9 | 18.8 | agent answered |
| epic_kitchen | [P18_12](videos/epic_kitchen/P18_12/steps.md) | 208.0 | 3 | 60 | 3 | 50.0 | 17.4 | 6.2 | agent answered |
| epic_kitchen | P19_05 (scores only) | 79.4 | 2 | 42 | 2 | 21.4 | 14.3 | 14.3 | agent answered |
| epic_kitchen | P26_01 (scores only) | 79.8 | 3 | 41 | 3 | 20.0 | 12.5 | 6.7 | agent answered |
| ego4d | [03f2ed96-1719-427d-acf4-8bf504f1d66d](videos/ego4d/03f2ed96-1719-427d-acf4-8bf504f1d66d/steps.md) | 176.8 | 3 | 46 | 3 | 75.0 | 40.0 | 62.5 | agent answered |
| ego4d | 181a2c5e-5b2c-4436-ba8d-26c7d7db4bb8 (scores only) | 316.0 | 3 | 51 | 3 | 64.3 | 27.3 | 21.4 | agent answered |
| ego4d | 3751590f-3a97-4024-845b-b800e5df6166 (scores only) | 308.0 | 3 | 54 | 3 | 20.0 | 21.4 | 33.3 | agent answered |
| ego4d | [6e0a6558-c212-4cab-b374-007671edb59c_1](videos/ego4d/6e0a6558-c212-4cab-b374-007671edb59c_1/steps.md) | 74.0 | 3 | 38 | 3 | 28.6 | 26.7 | 7.1 | agent answered |
| ego4d | 85f21d37-73c8-42e8-bdda-1ff89dd6eb15 (scores only) | 211.0 | 2 | 40 | 2 | 50.0 | 27.3 | 33.3 | agent answered |
| ego4d | 97eb4a18-87f2-47f2-9a67-11fca6bdae64 (scores only) | 308.0 | 3 | 56 | 3 | 32.1 | 25.0 | 17.9 | agent answered |
| ego4d | [a95dcb11-e878-47c0-9a3a-c2252aae40ba](videos/ego4d/a95dcb11-e878-47c0-9a3a-c2252aae40ba/steps.md) | 308.0 | 4 | 66 | 4 | 53.3 | 42.1 | 26.7 | agent answered |
| ego4d | c2e6d807-d903-4b64-98e1-2c07ca700c78_3 (scores only) | 56.6 | 3 | 36 | 3 | 15.4 | 12.5 | 7.7 | agent answered |
| ego4d | e2e4e68a-b464-4876-82ec-009b5a3cb257 (scores only) | 46.4 | 4 | 35 | 4 | 25.0 | 25.0 | 37.5 | agent answered |
| ego4d | [ec2e69c1-fd07-48ec-adff-0b2cf3ab25b6](videos/ego4d/ec2e69c1-fd07-48ec-adff-0b2cf3ab25b6/steps.md) | 82.4 | 4 | 48 | 4 | 0.0 | 0.0 | 0.0 | agent answered |

Full record = one video in every 3 of the list (the 1st, then every 3th after it) plus 1011_8212773822, 1155_5810255954: steps.md, harness_log.json (every notebook), trajectory.json (every prompt, question and reply), scenegraph_raw.json, evaluation.json, relation_diagnostics.json, semantic_alignment.json, video_info.json. The other videos keep evaluation.json, video_info.json, scenegraph_raw.json and relation_diagnostics.json.
