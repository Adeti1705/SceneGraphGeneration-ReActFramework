# Video 1155_5810255954 (vidor, 86.6 s): every step of version 7

**Looks used:** 4 of 4  |  **frames:** 51 of 51  |  **model calls:** 4  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 66.7%, precision 57.1%; exact words: recall 33.3%  |  **version 5 on this video:** lenient recall 33.3%, precision 18.2%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 1 9 20 25 29 43 46 54 57 78 81 85
- weak peaks (s): 5 15
- quiet stretches: 30-41 s, 67-76 s
- scene cuts (s): 2 5 16 20 26 47 82

## Step 2. The code prepares the start

- backbone frames (s): 0, 7.85, 15.71, 23.56, 31.42, 39.27, 47.13, 54.98, 62.84, 70.69, 78.55, 86.4
- budget: 4 looks and 51 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (12):** 0, 7.8, 15.8, 23.6, 31.4, 39.2, 47.2, 55, 62.8, 70.6, 78.6, 86.4 s  (reported back: 12; reply parsed: True)

**New entities:** E1 = child (boy in a dark blue shirt and black shorts with white stripes); E2 = dog (large white fluffy dog); E3 = floor (beige carpeted floor); E4 = sofa (grey sofa)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |
| 7.8 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |
| 15.8 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |
| 23.6 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 touching E2; E1 looking at E2 | - |
| 31.4 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |
| 39.2 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |
| 47.2 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |
| 55.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | - | - |
| 62.8 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 touching E2; E1 looking at E2 | - |
| 70.6 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |
| 78.6 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |
| 86.4 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |

**Next move:** look: Check when hugging ends and touching starts/ends around 18-25s, when touching around 62.8s starts/ends, and when hugging around 78.6s starts/ends.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (child) sitting on E3 (floor) | state | 0, 7.8, 15.8, 23.6, 31.4, 39.2, 47.2, 55, 62.8, 70.6, 78.6, 86.4 | 0-86.6 (confirmed) |
| R2 | E2 (dog) lying on E3 (floor) | state | 0, 7.8, 15.8, 23.6, 31.4, 39.2, 47.2, 55, 62.8, 70.6, 78.6, 86.4 | 0-86.6 (confirmed) |
| R3 | E1 (child) next to E2 (dog) | state | 0, 7.8, 15.8, 23.6, 31.4, 39.2, 47.2, 55, 62.8, 70.6, 78.6, 86.4 | 0-86.6 (confirmed) |
| R4 | E1 (child) hugging E2 (dog) | action | 0; 7.8; 15.8; 78.6 | 0-11.8 (seen once); 3.9-15.7 (seen once); 11.8-19.7 (seen once); 74.6-82.5 (seen once) |
| R5 | E1 (child) touching E2 (dog) | action | 23.6; 62.8 | 19.7-27.5 (seen once); 58.9-66.7 (seen once) |
| R6 | E1 (child) looking at E2 (dog) | action | 23.6; 31.4; 39.2; 47.2; 62.8; 70.6; 86.4 | 19.7-39.3 (seen once); 23.6-43.2 (seen once); 27.5-47.1 (seen once); 31.5-51.1 (seen once); 58.9-70.7 (seen once); 62.8-74.6 (seen once); 82.5-86.6 (seen once) |

**Still open:** R4 0-0 s (seen once); R4 7.8-7.8 s (seen once); R4 15.8-15.8 s (seen once); R4 78.6-78.6 s (seen once); R5 23.6-23.6 s (seen once); R5 62.8-62.8 s (seen once); R6 23.6-23.6 s (seen once); R6 31.4-31.4 s (seen once); R6 39.2-39.2 s (seen once); R6 47.2-47.2 s (seen once); R6 62.8-62.8 s (seen once); R6 70.6-70.6 s (seen once); R6 86.4-86.4 s (seen once)

**Budget after:** 3 look(s) and 39 frame(s) left

## Look 2 (look)

**Why this look:** Check when hugging ends and touching starts/ends around 18-25s, when touching around 62.8s starts/ends, and when hugging around 78.6s starts/ends.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 18-25.5 | 6 | When does E1 stop hugging E2 and start/stop touching E2? | 18.0-25.5 s, 6 frames |
| B | 60-65.5 | 6 | When does E1 start and stop touching E2? | 60.0-65.5 s, 6 frames |
| C | 75-84 | 8 | When does E1 start and stop hugging E2? | 75.0-84.0 s, 8 frames |

**Frames shown (20):** 18, 19.6, 21, 22.4, 24, 25.6, 60, 61.2, 62.2, 63.2, 64.4, 65.6, 75, 76.2, 77.6, 78.8, 80.2, 81.4, 82.8, 84 s  (reported back: 20; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 18.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |
| 19.6 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | - | - |
| 21.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |
| 22.4 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 holding E2; E1 touching E2 | - |
| 24.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 holding E2; E1 touching E2; E1 looking at E2 | - |
| 25.6 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2; E1 touching E2 | - |
| 60.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 holding E2; E1 touching E2; E1 looking at E2 | - |
| 61.2 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 holding E2; E1 touching E2 | - |
| 62.2 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 holding E2; E1 touching E2 | - |
| 63.2 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 touching E2; E1 looking at E2 | - |
| 64.4 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 touching E2; E1 looking at E2 | - |
| 65.6 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |
| 75.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |
| 76.2 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |
| 77.6 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |
| 78.8 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |
| 80.2 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |
| 81.4 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |
| 82.8 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |
| 84.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |

**Next move:** look: Resolve open hugging (R4) intervals at 0s, 7.8s, and 15.8s, and check strong peaks around 46-57s.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (child) sitting on E3 (floor) | state | 0, 7.8, 15.8, 18, 19.6, 21, 22.4, 23.6, 24, 25.6, 31.4, 39.2, 47.2, 55, 60, 61.2, 62.2, 62.8, 63.2, 64.4, 65.6, 70.6, 75, 76.2, 77.6, 78.6, 78.8, 80.2, 81.4, 82.8, 84, 86.4 | 0-86.6 (confirmed) |
| R2 | E2 (dog) lying on E3 (floor) | state | 0, 7.8, 15.8, 18, 19.6, 21, 22.4, 23.6, 24, 25.6, 31.4, 39.2, 47.2, 55, 60, 61.2, 62.2, 62.8, 63.2, 64.4, 65.6, 70.6, 75, 76.2, 77.6, 78.6, 78.8, 80.2, 81.4, 82.8, 84, 86.4 | 0-86.6 (confirmed) |
| R3 | E1 (child) next to E2 (dog) | state | 0, 7.8, 15.8, 18, 19.6, 21, 22.4, 23.6, 24, 25.6, 31.4, 39.2, 47.2, 55, 60, 61.2, 62.2, 62.8, 63.2, 64.4, 65.6, 70.6, 75, 76.2, 77.6, 78.6, 78.8, 80.2, 81.4, 82.8, 84, 86.4 | 0-86.6 (confirmed) |
| R4 | E1 (child) hugging E2 (dog) | action | 0; 7.8; 15.8, 18; 25.6; 77.6, 78.6, 78.8, 80.2 | 0-9.8 (seen once); 3.9-13.7 (seen once); 11.8-18.8 (start/end rough); 24.8-28.5 (seen once); 76.9-80.8 (confirmed) |
| R5 | E1 (child) touching E2 (dog) | action | 22.4, 23.6, 24, 25.6; 60, 61.2, 62.2, 62.8, 63.2, 64.4 | 21.7-28.5 (start/end rough); 57.5-65 (start/end rough) |
| R6 | E1 (child) looking at E2 (dog) | action | 21; 23.6, 24; 31.4; 39.2; 47.2; 60; 62.8, 63.2, 64.4, 65.6; 70.6; 75, 76.2; 81.4, 82.8, 84, 86.4 | 20.3-21.7 (seen once); 23-24.8 (confirmed); 28.5-43.2 (seen once); 32.4-47.1 (seen once); 36.4-51.1 (seen once); 57.5-60.6 (seen once); 62.5-71.6 (start/end rough); 66.4-74.1 (seen once); 68.6-76.9 (start/end rough); 80.8-86.6 (confirmed) |
| R7 | E1 (child) holding E2 (dog) | action | 22.4; 24; 60, 61.2, 62.2 | 21.7-23 (seen once); 23.8-24.8 (seen once); 57.5-62.5 (start/end rough) |

**Still open:** R4 0-0 s (seen once); R4 7.8-7.8 s (seen once); R4 15.8-18 s (start/end rough); R4 25.6-25.6 s (seen once); R5 22.4-25.6 s (start/end rough); R5 60-64.4 s (start/end rough); R6 21-21 s (seen once); R6 31.4-31.4 s (seen once); R6 39.2-39.2 s (seen once); R6 47.2-47.2 s (seen once); R6 60-60 s (seen once); R6 62.8-65.6 s (start/end rough); R6 70.6-70.6 s (seen once); R6 75-76.2 s (start/end rough); R7 22.4-22.4 s (seen once); R7 24-24 s (seen once); R7 60-62.2 s (start/end rough)

**Budget after:** 2 look(s) and 19 frame(s) left

## Look 3 (look)

**Why this look:** Resolve open hugging (R4) intervals at 0s, 7.8s, and 15.8s, and check strong peaks around 46-57s.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 0-9.5 | 6 | When does E1 hug E2 between 0 and 9.5 s? | 0.0-9.5 s, 6 frames |
| B | 14-18 | 4 | When does E1 start hugging E2 around 15.8 s? | 14.0-18.0 s, 4 frames |
| C | 45-58 | 6 | What actions happen at the strong peaks around 46, 54, and 57 s? | 45.0-58.0 s, 6 frames |

**Frames shown (16):** 0, 2, 3.8, 5.6, 7.6, 9.6, 14, 15.4, 16.6, 18, 45, 47.6, 50.2, 52.8, 55.4, 58 s  (reported back: 16; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |
| 2.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 holding E2; E1 looking at E2 | - |
| 3.8 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 holding E2; E1 looking at E2 | - |
| 5.6 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 touching E2; E1 looking at E2 | - |
| 7.6 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |
| 9.6 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |
| 14.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |
| 15.4 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 touching E2; E1 looking at E2 | - |
| 16.6 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |
| 18.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |
| 45.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |
| 47.6 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |
| 50.2 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 looking at E2 | - |
| 52.8 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | - | - |
| 55.4 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | - | - |
| 58.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | - | - |

**Next move:** look: Use the remaining 3 frames to bound the open hugging action R4 at 25.6 s.

**Notebook after look 3:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (child) sitting on E3 (floor) | state | 0, 2, 3.8, 5.6, 7.6, 7.8, 9.6, 14, 15.4, 15.8, 16.6, 18, 19.6, 21, 22.4, 23.6, 24, 25.6, 31.4, 39.2, 45, 47.2, 47.6, 50.2, 52.8, 55, 55.4, 58, 60, 61.2, 62.2, 62.8, 63.2, 64.4, 65.6, 70.6, 75, 76.2, 77.6, 78.6, 78.8, 80.2, 81.4, 82.8, 84, 86.4 | 0-86.6 (confirmed) |
| R2 | E2 (dog) lying on E3 (floor) | state | 0, 2, 3.8, 5.6, 7.6, 7.8, 9.6, 14, 15.4, 15.8, 16.6, 18, 19.6, 21, 22.4, 23.6, 24, 25.6, 31.4, 39.2, 45, 47.2, 47.6, 50.2, 52.8, 55, 55.4, 58, 60, 61.2, 62.2, 62.8, 63.2, 64.4, 65.6, 70.6, 75, 76.2, 77.6, 78.6, 78.8, 80.2, 81.4, 82.8, 84, 86.4 | 0-86.6 (confirmed) |
| R3 | E1 (child) next to E2 (dog) | state | 0, 2, 3.8, 5.6, 7.6, 7.8, 9.6, 14, 15.4, 15.8, 16.6, 18, 19.6, 21, 22.4, 23.6, 24, 25.6, 31.4, 39.2, 45, 47.2, 47.6, 50.2, 52.8, 55, 55.4, 58, 60, 61.2, 62.2, 62.8, 63.2, 64.4, 65.6, 70.6, 75, 76.2, 77.6, 78.6, 78.8, 80.2, 81.4, 82.8, 84, 86.4 | 0-86.6 (confirmed) |
| R4 | E1 (child) hugging E2 (dog) | action | 0; 7.6, 7.8; 15.8, 16.6, 18; 25.6; 45; 77.6, 78.6, 78.8, 80.2 | 0-1 (seen once); 6.6-8.7 (confirmed); 15.6-18.8 (confirmed); 24.8-28.5 (seen once); 42.1-46.1 (seen once); 76.9-80.8 (confirmed) |
| R5 | E1 (child) touching E2 (dog) | action | 5.6; 15.4; 22.4, 23.6, 24, 25.6; 60, 61.2, 62.2, 62.8, 63.2, 64.4 | 4.7-6.6 (seen once); 14.7-15.6 (seen once); 21.7-28.5 (start/end rough); 59-65 (confirmed) |
| R6 | E1 (child) looking at E2 (dog) | action | 2, 3.8, 5.6; 9.6; 14, 15.4; 21; 23.6, 24; 31.4; 39.2; 47.2, 47.6, 50.2; 60; 62.8, 63.2, 64.4, 65.6; 70.6; 75, 76.2; 81.4, 82.8, 84, 86.4 | 1-6.6 (confirmed); 8.7-12.7 (seen once); 10.9-15.6 (start/end rough); 20.3-21.7 (seen once); 23-24.8 (confirmed); 28.5-38.2 (seen once); 32.4-42.1 (seen once); 46.1-51.5 (start/end rough); 59-60.6 (seen once); 62.5-71.6 (start/end rough); 66.4-74.1 (seen once); 68.6-76.9 (start/end rough); 80.8-86.6 (confirmed) |
| R7 | E1 (child) holding E2 (dog) | action | 2, 3.8; 22.4; 24; 60, 61.2, 62.2 | 1-4.7 (confirmed); 21.7-23 (seen once); 23.8-24.8 (seen once); 59-62.5 (confirmed) |

**Still open:** R4 0-0 s (seen once); R4 25.6-25.6 s (seen once); R4 45-45 s (seen once); R5 5.6-5.6 s (seen once); R5 15.4-15.4 s (seen once); R5 22.4-25.6 s (start/end rough); R6 9.6-9.6 s (seen once); R6 14-15.4 s (start/end rough); R6 21-21 s (seen once); R6 31.4-31.4 s (seen once); R6 39.2-39.2 s (seen once); R6 47.2-50.2 s (start/end rough); R6 60-60 s (seen once); R6 62.8-65.6 s (start/end rough); R6 70.6-70.6 s (seen once); R6 75-76.2 s (start/end rough); R7 22.4-22.4 s (seen once); R7 24-24 s (seen once)

**Budget after:** 1 look(s) and 3 frame(s) left

## Look 4 (look)

**Why this look:** Use the remaining 3 frames to bound the open hugging action R4 at 25.6 s.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 24.5-27.5 | 3 | When does E1 hug E2 around 25.6 s? | 24.5-27.5 s, 3 frames |

**Frames shown (3):** 24.4, 26, 27.6 s  (reported back: 3; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 24.4 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 holding E2; E1 touching E2; E1 looking at E2 | - |
| 26.0 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |
| 27.6 | E1 E2 E3 E4 | E1 sitting on E3; E2 lying on E3; E1 next to E2 | E1 hugging E2 | - |

**Next move:** answer: Budget is spent and the hugging action around 25.6 s is now confirmed.

**Notebook after look 4:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (child) sitting on E3 (floor) | state | 0, 2, 3.8, 5.6, 7.6, 7.8, 9.6, 14, 15.4, 15.8, 16.6, 18, 19.6, 21, 22.4, 23.6, 24, 24.4, 25.6, 26, 27.6, 31.4, 39.2, 45, 47.2, 47.6, 50.2, 52.8, 55, 55.4, 58, 60, 61.2, 62.2, 62.8, 63.2, 64.4, 65.6, 70.6, 75, 76.2, 77.6, 78.6, 78.8, 80.2, 81.4, 82.8, 84, 86.4 | 0-86.6 (confirmed) |
| R2 | E2 (dog) lying on E3 (floor) | state | 0, 2, 3.8, 5.6, 7.6, 7.8, 9.6, 14, 15.4, 15.8, 16.6, 18, 19.6, 21, 22.4, 23.6, 24, 24.4, 25.6, 26, 27.6, 31.4, 39.2, 45, 47.2, 47.6, 50.2, 52.8, 55, 55.4, 58, 60, 61.2, 62.2, 62.8, 63.2, 64.4, 65.6, 70.6, 75, 76.2, 77.6, 78.6, 78.8, 80.2, 81.4, 82.8, 84, 86.4 | 0-86.6 (confirmed) |
| R3 | E1 (child) next to E2 (dog) | state | 0, 2, 3.8, 5.6, 7.6, 7.8, 9.6, 14, 15.4, 15.8, 16.6, 18, 19.6, 21, 22.4, 23.6, 24, 24.4, 25.6, 26, 27.6, 31.4, 39.2, 45, 47.2, 47.6, 50.2, 52.8, 55, 55.4, 58, 60, 61.2, 62.2, 62.8, 63.2, 64.4, 65.6, 70.6, 75, 76.2, 77.6, 78.6, 78.8, 80.2, 81.4, 82.8, 84, 86.4 | 0-86.6 (confirmed) |
| R4 | E1 (child) hugging E2 (dog) | action | 0; 7.6, 7.8; 15.8, 16.6, 18; 25.6, 26, 27.6; 45; 77.6, 78.6, 78.8, 80.2 | 0-1 (seen once); 6.6-8.7 (confirmed); 15.6-18.8 (confirmed); 25-29.5 (start/end rough); 42.1-46.1 (seen once); 76.9-80.8 (confirmed) |
| R5 | E1 (child) touching E2 (dog) | action | 5.6; 15.4; 22.4, 23.6, 24, 24.4, 25.6; 60, 61.2, 62.2, 62.8, 63.2, 64.4 | 4.7-6.6 (seen once); 14.7-15.6 (seen once); 21.7-25.8 (confirmed); 59-65 (confirmed) |
| R6 | E1 (child) looking at E2 (dog) | action | 2, 3.8, 5.6; 9.6; 14, 15.4; 21; 23.6, 24, 24.4; 31.4; 39.2; 47.2, 47.6, 50.2; 60; 62.8, 63.2, 64.4, 65.6; 70.6; 75, 76.2; 81.4, 82.8, 84, 86.4 | 1-6.6 (confirmed); 8.7-12.7 (seen once); 10.9-15.6 (start/end rough); 20.3-21.7 (seen once); 23-25 (confirmed); 29.5-38.2 (seen once); 33.4-42.1 (seen once); 46.1-51.5 (start/end rough); 59-60.6 (seen once); 62.5-71.6 (start/end rough); 66.4-74.1 (seen once); 68.6-76.9 (start/end rough); 80.8-86.6 (confirmed) |
| R7 | E1 (child) holding E2 (dog) | action | 2, 3.8; 22.4; 24, 24.4; 60, 61.2, 62.2 | 1-4.7 (confirmed); 21.7-23 (seen once); 23.8-25 (confirmed); 59-62.5 (confirmed) |

**Still open:** R4 0-0 s (seen once); R4 25.6-27.6 s (start/end rough); R4 45-45 s (seen once); R5 5.6-5.6 s (seen once); R5 15.4-15.4 s (seen once); R6 9.6-9.6 s (seen once); R6 14-15.4 s (start/end rough); R6 21-21 s (seen once); R6 31.4-31.4 s (seen once); R6 39.2-39.2 s (seen once); R6 47.2-50.2 s (start/end rough); R6 60-60 s (seen once); R6 62.8-65.6 s (start/end rough); R6 70.6-70.6 s (seen once); R6 75-76.2 s (start/end rough); R7 22.4-22.4 s (seen once)

**Budget after:** 0 look(s) and 0 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| child **sitting on** floor | 0-86.6 |
| dog **lying on** floor | 0-86.6 |
| child **next to** dog | 0-86.6 |
| child **hugging** dog | 0-1, 6.6-8.7, 15.6-18.8, 25-29.5, 42.1-46.1, 76.9-80.8 |
| child **touching** dog | 4.7-6.6, 14.7-15.6, 21.7-25.8, 59-65 |
| child **looking at** dog | 1-6.6, 8.7-15.6, 20.3-25, 29.5-42.1, 46.1-51.5, 59-60.6, 62.5-76.9, 80.8-86.6 |
| child **holding** dog | 1-4.7, 21.7-25, 59-62.5 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| child **shaking hand with** dog | 1.8-4.2, 21.6-25, 60-62.8 | child **holding** dog | 1-4.7, 21.7-25, 59-62.5 | same | close | same | 0.75 | yes |
| child **caressing** dog | 6.2-8.8, 15.6-19.8, 25.4-29, 43-46, 78-81 | child **hugging** dog | 0-1, 6.6-8.7, 15.6-18.8, 25-29.5, 42.1-46.1, 76.9-80.8 | same | close | same | 0.72 | yes |
| child **touching** dog | 35.6-38.4 | child **next to** dog | 0-86.6 | same | close | same | 0.03 | no |
| dog **lying on** floor | 0-86.6 | dog **lying on** floor | 0-86.6 | same | same | same | 1.00 | yes |
| child **sitting on** floor | 0-86.6 | child **sitting on** floor | 0-86.6 | same | same | same | 1.00 | yes |
| sofa **on** floor | 0-86.6 | (nothing close) |  |  |  |  |  | no |

**Right: 4 of 6.** Written but matching no human relation (3): child next to dog (0-86.6); child touching dog (4.7-6.6, 14.7-15.6, 21.7-25.8, 59-65); child looking at dog (1-6.6, 8.7-15.6, 20.3-25, 29.5-42.1, 46.1-51.5, 59-60.6, 62.5-76.9, 80.8-86.6)
