# Video ec2e69c1-fd07-48ec-adff-0b2cf3ab25b6 (ego4d, 82.4 s): every step of version 7

**Looks used:** 4 of 4  |  **frames:** 48 of 49  |  **model calls:** 4  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 0.0%, precision 0.0%; exact words: recall 0.0%  |  **version 5 on this video:** lenient recall 0.0%, precision 0.0%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 7 28 44 47 54
- weak peaks (s): 11 14 65
- quiet stretches: 30-42 s
- scene cuts (s): 5 7

## Step 2. The code prepares the start

- backbone frames (s): 0, 8.22, 16.44, 24.66, 32.88, 41.1, 49.32, 57.54, 65.76, 73.98, 82.2
- budget: 4 looks and 49 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (11):** 0, 8.2, 16.4, 24.6, 32.8, 41.2, 49.4, 57.6, 65.8, 74, 82.2 s  (reported back: 11; reply parsed: True)

**New entities:** E1 = adult (person in a black polo shirt (camera wearer)); E2 = table (round table with floral tablecloth); E3 = bowl (white plastic bowl with chips); E4 = plate (white plastic plate); E5 = cup (pink plastic cup); E6 = cup (yellow and white plastic cup); E7 = card (playing cards held by E1); E8 = adult (person in a blue jacket); E9 = adult (person in a yellow shirt); E10 = chair (wooden chair on the right); E11 = chair (green plastic chair); E12 = card (playing cards on the table)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E3; E1 touching E2 | - |
| 8.2 | E1 E2 E3 E4 E5 E6 E8 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2 | E1 touching E2 | - |
| 16.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 24.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E12 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 32.8 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E12 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 41.2 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 49.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E12 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 57.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E12 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 65.8 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E12 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 74.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E12 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 82.2 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |

**Next move:** look: Check when E1 stops holding E3 (0.5-8.0s), when E1 starts holding E7 (8.5-16.0s), and check strong change peaks at 28s and 44-54s.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E3 (bowl) on E2 (table) | state | 0, 8.2, 16.4, 24.6, 32.8, 41.2, 49.4, 57.6, 65.8, 74, 82.2 | 0-82.4 (confirmed) |
| R2 | E4 (plate) on E2 (table) | state | 0, 8.2, 16.4, 24.6, 32.8, 41.2, 49.4, 57.6, 65.8, 74, 82.2 | 0-82.4 (confirmed) |
| R3 | E5 (cup) on E2 (table) | state | 0, 8.2, 16.4, 24.6, 32.8, 41.2, 49.4, 57.6, 65.8, 74, 82.2 | 0-82.4 (confirmed) |
| R4 | E6 (cup) on E2 (table) | state | 0, 8.2, 16.4, 24.6, 32.8, 41.2, 49.4, 57.6, 65.8, 74, 82.2 | 0-82.4 (confirmed) |
| R5 | E1 (adult) next to E2 (table) | state | 0, 8.2, 16.4, 24.6, 32.8, 41.2, 49.4, 57.6, 65.8, 74, 82.2 | 0-82.4 (confirmed) |
| R6 | E8 (adult) next to E2 (table) | state | 0, 8.2, 16.4, 24.6, 32.8, 41.2, 49.4, 57.6, 65.8, 74, 82.2 | 0-82.4 (confirmed) |
| R7 | E9 (adult) next to E2 (table) | state | 0, 16.4, 24.6, 32.8, 41.2, 49.4, 57.6, 65.8, 74, 82.2 | 0-82.4 (confirmed) |
| R8 | E1 (adult) holding E3 (bowl) | action | 0 | 0-4.1 (seen once) |
| R9 | E1 (adult) touching E2 (table) | action | 0; 8.2 | 0-8.2 (seen once); 4.1-12.3 (seen once) |
| R10 | E1 (adult) holding E7 (card) | action | 16.4; 24.6; 32.8; 41.2; 49.4; 57.6; 65.8; 74; 82.2 | 12.3-20.5 (seen once); 20.5-28.7 (seen once); 28.7-37 (seen once); 37-45.3 (seen once); 45.3-53.5 (seen once); 53.5-61.7 (seen once); 61.7-69.9 (seen once); 69.9-78.1 (seen once); 78.1-82.4 (seen once) |
| R11 | E1 (adult) looking at E7 (card) | action | 16.4; 24.6; 32.8; 41.2; 49.4; 57.6; 65.8; 74; 82.2 | 12.3-20.5 (seen once); 20.5-28.7 (seen once); 28.7-37 (seen once); 37-45.3 (seen once); 45.3-53.5 (seen once); 53.5-61.7 (seen once); 61.7-69.9 (seen once); 69.9-78.1 (seen once); 78.1-82.4 (seen once) |
| R12 | E12 (card) on E2 (table) | state | 24.6, 32.8, 49.4, 57.6, 65.8, 74 | 20.5-78.1 (start/end rough) |

**Still open:** R8 0-0 s (seen once); R9 0-0 s (seen once); R9 8.2-8.2 s (seen once); R10 16.4-16.4 s (seen once); R10 24.6-24.6 s (seen once); R10 32.8-32.8 s (seen once); R10 41.2-41.2 s (seen once); R10 49.4-49.4 s (seen once); R10 57.6-57.6 s (seen once); R10 65.8-65.8 s (seen once); R10 74-74 s (seen once); R10 82.2-82.2 s (seen once); R11 16.4-16.4 s (seen once); R11 24.6-24.6 s (seen once); R11 32.8-32.8 s (seen once); R11 41.2-41.2 s (seen once); R11 49.4-49.4 s (seen once); R11 57.6-57.6 s (seen once); R11 65.8-65.8 s (seen once); R11 74-74 s (seen once); R11 82.2-82.2 s (seen once); R12 24.6-74 s (start/end rough)

**Budget after:** 3 look(s) and 38 frame(s) left

## Look 2 (look)

**Why this look:** Check when E1 stops holding E3 (0.5-8.0s), when E1 starts holding E7 (8.5-16.0s), and check strong change peaks at 28s and 44-54s.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 0.5-8 | 6 | When does E1 stop holding E3? | 0.5-8.0 s, 6 frames |
| B | 8.5-16 | 6 | When does E1 start holding E7? | 8.5-16.0 s, 6 frames |
| C | 26.5-30 | 4 | What happens around the 28s peak? | 26.5-30.0 s, 4 frames |
| D | 43-56 | 6 | What happens around the 44s, 47s, and 54s peaks? | 43.0-56.0 s, 6 frames |

**Frames shown (22):** 0.4, 2, 3.6, 5, 6.4, 8, 8.4, 10, 11.6, 13, 14.4, 16, 26.4, 27.6, 28.8, 30, 43, 45.6, 48.2, 50.8, 53.4, 56 s  (reported back: 22; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.4 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 touching E3; E1 touching E2 | - |
| 2.0 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | - | - |
| 3.6 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | - | - |
| 5.0 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 touching E2 | - |
| 6.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E7 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 touching E7 | - |
| 8.0 | E1 E2 E3 E4 E5 E6 E7 E8 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2 | E1 holding E7; E1 touching E2 | - |
| 8.4 | E1 E2 E3 E4 E5 E6 E7 E8 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2 | E1 holding E7; E1 touching E2 | - |
| 10.0 | E1 E2 E3 E4 E5 E7 E8 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E1 next to E2; E8 next to E2 | E1 holding E7; E1 touching E2 | - |
| 11.6 | E1 E2 E3 E4 E5 E6 E7 E8 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 13.0 | E1 E2 E3 E4 E5 E6 E7 E8 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 14.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 16.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 26.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 27.6 | E1 E2 E3 E4 E5 E6 E7 E8 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E12 on E2; E1 next to E2; E8 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 28.8 | E1 E2 E3 E4 E5 E6 E7 E8 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E12 on E2; E1 next to E2; E8 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 30.0 | E1 E2 E3 E4 E5 E6 E7 E8 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 43.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 45.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E12 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 48.2 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 50.8 | E1 E2 E3 E4 E5 E6 E7 E8 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E12 on E2; E1 next to E2; E8 next to E2 | E1 holding E7; E1 touching E12 | - |
| 53.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |
| 56.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E12 on E2; E1 next to E2; E8 next to E2; E9 next to E2 | E1 holding E7; E1 looking at E7 | - |

**Accepted without looking again:** R8: E1 holding/touching E3 is a brief action at the start of the video (0-0.4s)

**Next move:** look: Check the weak peak around 65s to see if E1 plays or picks up cards.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E3 (bowl) on E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 65.8, 74, 82.2 | 0-82.4 (confirmed) |
| R2 | E4 (plate) on E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 65.8, 74, 82.2 | 0-82.4 (confirmed) |
| R3 | E5 (cup) on E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 65.8, 74, 82.2 | 0-82.4 (confirmed) |
| R4 | E6 (cup) on E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 11.6, 13, 14.4, 16, 16.4, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 65.8, 74, 82.2 | 0-82.4 (confirmed) |
| R5 | E1 (adult) next to E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 65.8, 74, 82.2 | 0-82.4 (confirmed) |
| R6 | E8 (adult) next to E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 65.8, 74, 82.2 | 0-82.4 (confirmed) |
| R7 | E9 (adult) next to E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 14.4, 16, 16.4, 24.6, 26.4, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 53.4, 56, 57.6, 65.8, 74, 82.2 | 0-82.4 (confirmed) |
| R8 | E1 (adult) holding E3 (bowl) | action | 0 | 0-0.2 (seen once) ACCEPTED: E1 holding/touching E3 is a brief action at the start of the video (0-0.4s) |
| R9 | E1 (adult) touching E2 (table) | action | 0, 0.4; 5; 8, 8.2, 8.4, 10 | 0-1.2 (confirmed); 4.3-5.7 (seen once); 7.2-10.8 (confirmed) |
| R10 | E1 (adult) holding E7 (card) | action | 8, 8.4, 10, 11.6, 13, 14.4, 16, 16.4; 24.6, 26.4, 27.6, 28.8, 30, 32.8; 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6; 65.8; 74; 82.2 | 7.2-20.5 (start/end rough); 15.5-37 (start/end rough); 23.8-61.7 (start/end rough); 36.1-69.9 (seen once); 40.2-78.1 (seen once); 44.3-82.4 (seen once) |
| R11 | E1 (adult) looking at E7 (card) | action | 11.6, 13, 14.4, 16, 16.4; 24.6, 26.4, 27.6, 28.8, 30, 32.8; 41.2, 43, 45.6, 48.2, 49.4; 53.4, 56, 57.6; 65.8; 74; 82.2 | 10.8-33.6 (start/end rough); 17.3-41.8 (start/end rough); 25.6-50.1 (start/end rough); 52.1-61.7 (start/end rough); 58.3-69.9 (seen once); 62.4-78.1 (seen once); 66.5-82.4 (seen once) |
| R12 | E12 (card) on E2 (table) | state | 24.6, 27.6, 28.8, 32.8, 45.6, 49.4, 50.8, 56, 57.6, 65.8, 74 | 20.5-78.1 (start/end rough) |
| R13 | E1 (adult) touching E3 (bowl) | action | 0.4 | 0.2-1.2 (seen once) |
| R14 | E7 (card) on E2 (table) | state | 6.4 | 5.7-7.2 (confirmed) |
| R15 | E1 (adult) touching E7 (card) | action | 6.4 | 5.7-7.2 (seen once) |
| R16 | E1 (adult) touching E12 (card) | action | 50.8 | 50.1-53.4 (seen once) |

**Still open:** R9 5-5 s (seen once); R10 8-16.4 s (start/end rough); R10 24.6-32.8 s (start/end rough); R10 41.2-57.6 s (start/end rough); R10 65.8-65.8 s (seen once); R10 74-74 s (seen once); R10 82.2-82.2 s (seen once); R11 11.6-16.4 s (start/end rough); R11 24.6-32.8 s (start/end rough); R11 41.2-49.4 s (start/end rough); R11 53.4-57.6 s (start/end rough); R11 65.8-65.8 s (seen once); R11 74-74 s (seen once); R11 82.2-82.2 s (seen once); R12 24.6-74 s (start/end rough); R13 0.4-0.4 s (seen once); R15 6.4-6.4 s (seen once); R16 50.8-50.8 s (seen once)

**Budget after:** 2 look(s) and 16 frame(s) left

## Look 3 (look)

**Why this look:** Check the weak peak around 65s to see if E1 plays or picks up cards.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 62-68 | 5 | What happens around the 65s peak? | 62.0-68.0 s, 5 frames |

**Frames shown (5):** 62, 63.6, 65, 66.4, 68 s  (reported back: 5; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 62.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |
| 63.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |
| 65.0 | E1 E2 E3 E4 E5 E6 E7 E8 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |
| 66.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E12 on E2; E1 next to E2; E8 next to E2; E9 next to E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |
| 68.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E12 on E2; E1 next to E2; E8 next to E2; E9 next to E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |

**Accepted without looking again:** R13: brief touch on the bowl at the start of the video; R15: brief touch on the cards on the table; R16: brief touch on the cards on the table

**Next move:** look: Check the remaining gaps for E1 holding/looking at E7 (16-24s and 74-82s) using the final look.

**Notebook after look 3:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E3 (bowl) on E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 62, 63.6, 65, 65.8, 66.4, 68, 74, 82.2 | 0-82.4 (confirmed) |
| R2 | E4 (plate) on E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 62, 63.6, 65, 65.8, 66.4, 68, 74, 82.2 | 0-82.4 (confirmed) |
| R3 | E5 (cup) on E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 62, 63.6, 65, 65.8, 66.4, 68, 74, 82.2 | 0-82.4 (confirmed) |
| R4 | E6 (cup) on E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 11.6, 13, 14.4, 16, 16.4, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 62, 63.6, 65, 65.8, 66.4, 68, 74, 82.2 | 0-82.4 (confirmed) |
| R5 | E1 (adult) next to E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 62, 63.6, 65, 65.8, 66.4, 68, 74, 82.2 | 0-82.4 (confirmed) |
| R6 | E8 (adult) next to E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 62, 63.6, 65, 65.8, 66.4, 68, 74, 82.2 | 0-82.4 (confirmed) |
| R7 | E9 (adult) next to E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 14.4, 16, 16.4, 24.6, 26.4, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 53.4, 56, 57.6, 62, 63.6, 65.8, 66.4, 68, 74, 82.2 | 0-82.4 (confirmed) |
| R8 | E1 (adult) holding E3 (bowl) | action | 0 | 0-0.2 (seen once) ACCEPTED: E1 holding/touching E3 is a brief action at the start of the video (0-0.4s) |
| R9 | E1 (adult) touching E2 (table) | action | 0, 0.4; 5; 8, 8.2, 8.4, 10 | 0-1.2 (confirmed); 4.3-5.7 (seen once); 7.2-10.8 (confirmed) |
| R10 | E1 (adult) holding E7 (card) | action | 8, 8.4, 10, 11.6, 13, 14.4, 16, 16.4; 24.6, 26.4, 27.6, 28.8, 30, 32.8; 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6; 62, 63.6, 65, 65.8, 66.4, 68; 74; 82.2 | 7.2-20.5 (start/end rough); 15.5-37 (start/end rough); 23.8-59.8 (start/end rough); 34.2-71 (start/end rough); 40.2-78.1 (seen once); 44.3-82.4 (seen once) |
| R11 | E1 (adult) looking at E7 (card) | action | 11.6, 13, 14.4, 16, 16.4; 24.6, 26.4, 27.6, 28.8, 30, 32.8; 41.2, 43, 45.6, 48.2, 49.4; 53.4, 56, 57.6; 62, 63.6, 65, 65.8, 66.4, 68; 74; 82.2 | 10.8-33.6 (start/end rough); 17.3-41.8 (start/end rough); 25.6-50.1 (start/end rough); 52.1-59.8 (start/end rough); 56.4-71 (start/end rough); 62.4-78.1 (seen once); 66.5-82.4 (seen once) |
| R12 | E12 (card) on E2 (table) | state | 24.6, 27.6, 28.8, 32.8, 45.6, 49.4, 50.8, 56, 57.6, 65.8, 66.4, 68, 74 | 20.5-78.1 (start/end rough) |
| R13 | E1 (adult) touching E3 (bowl) | action | 0.4 | 0.2-1.2 (seen once) ACCEPTED: brief touch on the bowl at the start of the video |
| R14 | E7 (card) on E2 (table) | state | 6.4 | 5.7-7.2 (confirmed) |
| R15 | E1 (adult) touching E7 (card) | action | 6.4 | 5.7-7.2 (seen once) ACCEPTED: brief touch on the cards on the table |
| R16 | E1 (adult) touching E12 (card) | action | 50.8 | 50.1-53.4 (seen once) ACCEPTED: brief touch on the cards on the table |
| R17 | E1 (adult) sitting on E11 (chair) | state | 62, 63.6, 65; 66.4, 68 | 59.8-65.4 (start/end rough); 66.1-71 (start/end rough) |

**Still open:** R9 5-5 s (seen once); R10 8-16.4 s (start/end rough); R10 24.6-32.8 s (start/end rough); R10 41.2-57.6 s (start/end rough); R10 62-68 s (start/end rough); R10 74-74 s (seen once); R10 82.2-82.2 s (seen once); R11 11.6-16.4 s (start/end rough); R11 24.6-32.8 s (start/end rough); R11 41.2-49.4 s (start/end rough); R11 53.4-57.6 s (start/end rough); R11 62-68 s (start/end rough); R11 74-74 s (seen once); R11 82.2-82.2 s (seen once); R12 24.6-74 s (start/end rough); R17 62-65 s (start/end rough); R17 66.4-68 s (start/end rough)

**Budget after:** 1 look(s) and 11 frame(s) left

## Look 4 (look)

**Why this look:** Check the remaining gaps for E1 holding/looking at E7 (16-24s and 74-82s) using the final look.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 16-24 | 5 | Is E1 holding and looking at E7 between 16s and 24s? | 16.0-24.0 s, 5 frames |
| B | 74-82 | 5 | Is E1 holding and looking at E7 between 74s and 82s? | 74.0-82.0 s, 5 frames |

**Frames shown (10):** 16, 18, 20, 22, 24, 74, 76, 78, 80, 82 s  (reported back: 10; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 16.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |
| 18.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |
| 20.0 | E1 E2 E3 E4 E5 E6 E7 E8 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |
| 22.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |
| 24.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |
| 74.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2; E12 on E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |
| 76.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2; E12 on E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |
| 78.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2; E12 on E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |
| 80.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |
| 82.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E3 on E2; E4 on E2; E5 on E2; E6 on E2; E1 next to E2; E8 next to E2; E9 next to E2; E1 sitting on E11 | E1 holding E7; E1 looking at E7 | - |

**Next move:** answer: Budget is spent (0 looks left).

**Notebook after look 4:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E3 (bowl) on E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 18, 20, 22, 24, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 62, 63.6, 65, 65.8, 66.4, 68, 74, 76, 78, 80, 82, 82.2 | 0-82.4 (confirmed) |
| R2 | E4 (plate) on E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 18, 20, 22, 24, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 62, 63.6, 65, 65.8, 66.4, 68, 74, 76, 78, 80, 82, 82.2 | 0-82.4 (confirmed) |
| R3 | E5 (cup) on E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 18, 20, 22, 24, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 62, 63.6, 65, 65.8, 66.4, 68, 74, 76, 78, 80, 82, 82.2 | 0-82.4 (confirmed) |
| R4 | E6 (cup) on E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 11.6, 13, 14.4, 16, 16.4, 18, 20, 22, 24, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 62, 63.6, 65, 65.8, 66.4, 68, 74, 76, 78, 80, 82, 82.2 | 0-82.4 (confirmed) |
| R5 | E1 (adult) next to E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 18, 20, 22, 24, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 62, 63.6, 65, 65.8, 66.4, 68, 74, 76, 78, 80, 82, 82.2 | 0-82.4 (confirmed) |
| R6 | E8 (adult) next to E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 8, 8.2, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 18, 20, 22, 24, 24.6, 26.4, 27.6, 28.8, 30, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6, 62, 63.6, 65, 65.8, 66.4, 68, 74, 76, 78, 80, 82, 82.2 | 0-82.4 (confirmed) |
| R7 | E9 (adult) next to E2 (table) | state | 0, 0.4, 2, 3.6, 5, 6.4, 14.4, 16, 16.4, 18, 22, 24, 24.6, 26.4, 32.8, 41.2, 43, 45.6, 48.2, 49.4, 53.4, 56, 57.6, 62, 63.6, 65.8, 66.4, 68, 74, 76, 78, 80, 82, 82.2 | 0-82.4 (confirmed) |
| R8 | E1 (adult) holding E3 (bowl) | action | 0 | 0-0.2 (seen once) ACCEPTED: E1 holding/touching E3 is a brief action at the start of the video (0-0.4s) |
| R9 | E1 (adult) touching E2 (table) | action | 0, 0.4; 5; 8, 8.2, 8.4, 10 | 0-1.2 (confirmed); 4.3-5.7 (seen once); 7.2-10.8 (confirmed) |
| R10 | E1 (adult) holding E7 (card) | action | 8, 8.4, 10, 11.6, 13, 14.4, 16, 16.4, 18, 20, 22, 24, 24.6, 26.4, 27.6, 28.8, 30, 32.8; 41.2, 43, 45.6, 48.2, 49.4, 50.8, 53.4, 56, 57.6; 62, 63.6, 65, 65.8, 66.4, 68; 74, 76, 78, 80, 82, 82.2 | 7.2-37 (start/end rough); 23.8-59.8 (start/end rough); 34.2-71 (start/end rough); 40.2-82.4 (start/end rough) |
| R11 | E1 (adult) looking at E7 (card) | action | 11.6, 13, 14.4, 16, 16.4, 18, 20, 22, 24, 24.6, 26.4, 27.6, 28.8, 30, 32.8; 41.2, 43, 45.6, 48.2, 49.4; 53.4, 56, 57.6; 62, 63.6, 65, 65.8, 66.4, 68; 74, 76, 78, 80, 82, 82.2 | 10.8-41.8 (start/end rough); 25.6-50.1 (start/end rough); 52.1-59.8 (start/end rough); 56.4-71 (start/end rough); 62.4-82.4 (start/end rough) |
| R12 | E12 (card) on E2 (table) | state | 24.6, 27.6, 28.8, 32.8, 45.6, 49.4, 50.8, 56, 57.6, 65.8, 66.4, 68, 74, 76, 78 | 24.3-79 (confirmed) |
| R13 | E1 (adult) touching E3 (bowl) | action | 0.4 | 0.2-1.2 (seen once) ACCEPTED: brief touch on the bowl at the start of the video |
| R14 | E7 (card) on E2 (table) | state | 6.4 | 5.7-7.2 (confirmed) |
| R15 | E1 (adult) touching E7 (card) | action | 6.4 | 5.7-7.2 (seen once) ACCEPTED: brief touch on the cards on the table |
| R16 | E1 (adult) touching E12 (card) | action | 50.8 | 50.1-53.4 (seen once) ACCEPTED: brief touch on the cards on the table |
| R17 | E1 (adult) sitting on E11 (chair) | state | 16; 18, 20, 22, 24; 62, 63.6, 65; 66.4, 68, 74, 76, 78, 80, 82 | 15.2-16.2 (confirmed); 17.2-24.3 (confirmed); 59.8-65.4 (start/end rough); 66.1-82.1 (confirmed) |

**Still open:** R9 5-5 s (seen once); R10 8-32.8 s (start/end rough); R10 41.2-57.6 s (start/end rough); R10 62-68 s (start/end rough); R10 74-82.2 s (start/end rough); R11 11.6-32.8 s (start/end rough); R11 41.2-49.4 s (start/end rough); R11 53.4-57.6 s (start/end rough); R11 62-68 s (start/end rough); R11 74-82.2 s (start/end rough); R17 62-65 s (start/end rough)

**Budget after:** 0 look(s) and 1 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| bowl **on** table | 0-82.4 |
| plate **on** table | 0-82.4 |
| cup **on** table | 0-82.4 |
| cup **on** table | 0-82.4 |
| adult **next to** table | 0-82.4 |
| adult **next to** table | 0-82.4 |
| adult **next to** table | 0-82.4 |
| adult **holding** bowl | 0-0.2 |
| adult **touching** table | 0-1.2, 4.3-10.8 |
| adult **holding** card | 7.2-82.4 |
| adult **looking at** card | 10.8-50.1, 52.1-82.4 |
| card **on** table | 24.3-79 |
| adult **touching** bowl | 0.2-1.2 |
| card **on** table | 5.7-7.2 |
| adult **touching** card | 5.7-7.2 |
| adult **touching** card | 50.1-53.4 |
| adult **sitting on** chair | 15.2-24.3, 59.8-82.1 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| adult **holding** card | 9.4-175.4 | adult **holding** card | 7.2-82.4 | same | same | same | 0.43 | no |
| adult **holding** card | 6.8-26.8 | adult **holding** card | 7.2-82.4 | same | same | same | 0.26 | no |
| adult **holding** card | 43.6-64.8 | adult **holding** card | 7.2-82.4 | same | same | same | 0.28 | no |
| adult **holding** card | 6-175.4 | adult **holding** card | 7.2-82.4 | same | same | same | 0.44 | no |
| cup **on** table | 0-175.4 | bowl **on** table | 0-82.4 | close | same | same | 0.47 | no |
| cup **on** table | 0-175.4 | bowl **on** table | 0-82.4 | close | same | same | 0.47 | no |
| plate **on** table | 0-175.4 | bowl **on** table | 0-82.4 | close | same | same | 0.47 | no |
| plate **on** table | 0-175.4 | bowl **on** table | 0-82.4 | close | same | same | 0.47 | no |
| adult **moving** plate | 0-1.6 | adult **touching** bowl | 0.2-1.2 | same | different | close | 0.62 | no |

**Right: 0 of 9.** Written but matching no human relation (12): bowl on table (0-82.4); plate on table (0-82.4); cup on table (0-82.4, 0-82.4); adult next to table (0-82.4, 0-82.4, 0-82.4); adult holding bowl (0-0.2); adult touching table (0-1.2, 4.3-10.8); adult holding card (7.2-82.4); adult looking at card (10.8-50.1, 52.1-82.4); card on table (24.3-79, 5.7-7.2); adult touching bowl (0.2-1.2); adult touching card (5.7-7.2, 50.1-53.4); adult sitting on chair (15.2-24.3, 59.8-82.1)
