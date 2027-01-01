# Video 03f2ed96-1719-427d-acf4-8bf504f1d66d (ego4d, 176.8 s): every step of version 7

**Looks used:** 3 of 4  |  **frames:** 46 of 72  |  **model calls:** 3  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 75.0%, precision 40.0%; exact words: recall 37.5%  |  **version 5 on this video:** lenient recall 62.5%, precision 25.0%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 3 6 12 18 21 24 26 31 40 70 72 99 103 159 168
- weak peaks (s): 0 64 90 109 123 128 131 135 137 141 148 165 172
- quiet stretches: 42-51 s
- scene cuts (s): 18 19 27 29 31 41

## Step 2. The code prepares the start

- backbone frames (s): 0, 11.77, 23.55, 35.32, 47.09, 58.87, 70.64, 82.41, 94.19, 105.96, 117.73, 129.51, 141.28, 153.05, 164.83, 176.6
- budget: 4 looks and 72 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (16):** 0, 11.8, 23.6, 35.4, 47, 58.8, 70.6, 82.4, 94.2, 106, 117.8, 129.6, 141.2, 153, 164.8, 176.6 s  (reported back: 16; reply parsed: True)

**New entities:** E1 = adult (person in a blue shirt and beige pants); E2 = door (white louvered door with a brass doorknob); E3 = brush (paintbrush); E4 = others (paint roller); E5 = can (round paint can); E6 = tray (white paint tray); E7 = mat (black mat on the drop cloth); E8 = cloth (white drop cloth on the floor); E9 = floor (tiled floor); E10 = glasses (glasses hanging on E1's shirt)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E5 E6 E7 E8 E9 E10 | E1 standing on E9; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E3 on E5; E6 on E8 | - | - |
| 11.8 | E1 E2 E4 E5 E7 E8 E9 | E1 standing on E9; E8 on E9; E7 on E8; E5 on E7 | E1 holding E4; E1 touching E2; E1 painting E2 | - |
| 23.6 | E1 E2 E3 E7 E8 E9 | E1 standing on E9; E8 on E9; E7 on E8 | E1 holding E3; E1 touching E2; E1 painting E2 | - |
| 35.4 | E1 E2 E3 E7 E8 E9 | E1 standing on E9; E8 on E9; E7 on E8 | E1 holding E3; E1 touching E2; E1 painting E2 | - |
| 47.0 | E1 E2 E3 E8 E9 | E1 standing on E9; E8 on E9 | E1 holding E3; E1 touching E2; E1 painting E2 | - |
| 58.8 | E1 E2 E3 E7 E8 E9 | E1 standing on E9; E8 on E9; E7 on E8 | E1 holding E3; E1 touching E2; E1 painting E2 | - |
| 70.6 | E1 E2 E3 E5 E7 E8 E9 | E1 standing on E8; E8 on E9; E7 on E8; E5 on E7 | E1 holding E3; E1 painting E2 | - |
| 82.4 | E1 E2 E3 E5 E6 E7 E8 E9 E10 | E8 on E9; E7 on E8; E5 on E7; E6 on E8; E10 hanging from E1 | E1 holding E3; E1 touching E2; E1 painting E2 | - |
| 94.2 | E1 E2 E3 E5 E6 E7 E8 E9 E10 | E1 sitting on E8; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E10 hanging from E1 | E1 holding E3; E1 touching E2; E1 painting E2 | - |
| 106.0 | E1 E2 E3 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E10 hanging from E1 | E1 holding E3 | - |
| 117.8 | E1 E2 E3 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E10 hanging from E1 | E1 holding E3 | - |
| 129.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E8 on E9; E7 on E8; E5 on E7; E3 on E5; E6 on E8; E10 hanging from E1 | E1 holding E4; E1 touching E2; E1 painting E2 | - |
| 141.2 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E4 on E6; E10 hanging from E1 | E1 holding E3; E1 painting E2 | - |
| 153.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E4 on E6; E10 hanging from E1 | E1 holding E3; E1 painting E2 | - |
| 164.8 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E4 on E6; E10 hanging from E1 | E1 holding E3; E1 painting E2 | - |
| 176.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E8 on E9; E7 on E8; E5 on E7; E3 on E5; E6 on E8; E4 on E6; E10 hanging from E1 | - | - |

**Next move:** look: Check tool switches and start/stop times of painting with the roller and brush.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) standing on E9 (floor) | state | 0, 11.8, 23.6, 35.4, 47, 58.8 | 0-64.7 (start/end rough) |
| R2 | E10 (glasses) hanging from E1 (adult) | state | 0, 82.4, 94.2, 106, 117.8, 129.6, 141.2, 153, 164.8, 176.6 | 0-176.8 (confirmed) |
| R3 | E8 (cloth) on E9 (floor) | state | 0, 11.8, 23.6, 35.4, 47, 58.8, 70.6, 82.4, 94.2, 106, 117.8, 129.6, 141.2, 153, 164.8, 176.6 | 0-176.8 (confirmed) |
| R4 | E7 (mat) on E8 (cloth) | state | 0, 11.8, 23.6, 35.4, 58.8, 70.6, 82.4, 94.2, 106, 117.8, 129.6, 141.2, 153, 164.8, 176.6 | 0-176.8 (confirmed) |
| R5 | E5 (can) on E7 (mat) | state | 0, 11.8, 70.6, 82.4, 94.2, 106, 117.8, 129.6, 141.2, 153, 164.8, 176.6 | 0-176.8 (confirmed) |
| R6 | E3 (brush) on E5 (can) | state | 0; 129.6; 176.6 | 0-35.3 (start/end rough); 123.7-135.4 (start/end rough); 170.7-176.8 (start/end rough) |
| R7 | E6 (tray) on E8 (cloth) | state | 0, 82.4, 94.2, 106, 117.8, 129.6, 141.2, 153, 164.8, 176.6 | 0-176.8 (confirmed) |
| R8 | E1 (adult) holding E4 (others) | action | 11.8; 129.6 | 5.9-76.5 (seen once); 123.7-135.4 (seen once) |
| R9 | E1 (adult) touching E2 (door) | action | 11.8; 23.6; 35.4; 47; 58.8; 82.4; 94.2; 129.6 | 5.9-41.2 (seen once); 11.8-47.1 (seen once); 17.7-53 (seen once); 23.5-58.8 (seen once); 29.4-64.7 (seen once); 76.5-94.2 (seen once); 82.4-100.1 (seen once); 123.7-135.4 (seen once) |
| R10 | E1 (adult) painting E2 (door) | action | 11.8; 23.6; 35.4; 47; 58.8; 70.6; 82.4; 94.2; 129.6; 141.2; 153; 164.8 | 5.9-58.9 (seen once); 11.8-64.8 (seen once); 17.7-70.7 (seen once); 23.5-76.5 (seen once); 29.4-82.4 (seen once); 35.3-88.3 (seen once); 41.2-94.2 (seen once); 47.1-100.1 (seen once); 123.7-153.1 (seen once); 129.5-158.9 (seen once); 135.4-164.8 (seen once); 141.3-170.7 (seen once) |
| R11 | E1 (adult) holding E3 (brush) | action | 23.6; 35.4; 47; 58.8; 70.6; 82.4; 94.2; 106; 117.8; 141.2; 153; 164.8 | 11.8-76.6 (seen once); 17.7-82.5 (seen once); 23.5-88.3 (seen once); 29.4-94.2 (seen once); 35.3-100.1 (seen once); 41.2-106 (seen once); 47.1-111.9 (seen once); 53-117.8 (seen once); 58.9-123.7 (seen once); 135.4-158.9 (seen once); 141.3-164.8 (seen once); 147.2-170.7 (seen once) |
| R12 | E1 (adult) standing on E8 (cloth) | state | 70.6 | 64.7-76.5 (start/end rough) |
| R13 | E1 (adult) sitting on E8 (cloth) | state | 94.2 | 88.3-100.1 (start/end rough) |
| R14 | E1 (adult) sitting on E7 (mat) | state | 106, 117.8, 129.6, 141.2, 153, 164.8, 176.6 | 100.1-176.8 (start/end rough) |
| R15 | E4 (others) on E6 (tray) | state | 141.2, 153, 164.8, 176.6 | 135.4-176.8 (start/end rough) |

**Still open:** R1 0-58.8 s (start/end rough); R6 0-0 s (start/end rough); R6 129.6-129.6 s (start/end rough); R6 176.6-176.6 s (start/end rough); R8 11.8-11.8 s (seen once); R8 129.6-129.6 s (seen once); R9 11.8-11.8 s (seen once); R9 23.6-23.6 s (seen once); R9 35.4-35.4 s (seen once); R9 47-47 s (seen once); R9 58.8-58.8 s (seen once); R9 82.4-82.4 s (seen once); R9 94.2-94.2 s (seen once); R9 129.6-129.6 s (seen once); R10 11.8-11.8 s (seen once); R10 23.6-23.6 s (seen once); R10 35.4-35.4 s (seen once); R10 47-47 s (seen once); R10 58.8-58.8 s (seen once); R10 70.6-70.6 s (seen once); R10 82.4-82.4 s (seen once); R10 94.2-94.2 s (seen once); R10 129.6-129.6 s (seen once); R10 141.2-141.2 s (seen once); R10 153-153 s (seen once); R10 164.8-164.8 s (seen once); R11 23.6-23.6 s (seen once); R11 35.4-35.4 s (seen once); R11 47-47 s (seen once); R11 58.8-58.8 s (seen once); R11 70.6-70.6 s (seen once); R11 82.4-82.4 s (seen once); R11 94.2-94.2 s (seen once); R11 106-106 s (seen once); R11 117.8-117.8 s (seen once); R11 141.2-141.2 s (seen once); R11 153-153 s (seen once); R11 164.8-164.8 s (seen once); R12 70.6-70.6 s (start/end rough); R13 94.2-94.2 s (start/end rough); R14 106-176.6 s (start/end rough); R15 141.2-176.6 s (start/end rough)

**Budget after:** 3 look(s) and 56 frame(s) left

## Look 2 (look)

**Why this look:** Check tool switches and start/stop times of painting with the roller and brush.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 0-12 | 6 | When does E1 pick up E4 and start painting E2? | 0.0-12.0 s, 6 frames |
| B | 12-24 | 6 | When does E1 switch from E4 to E3? | 12.0-24.0 s, 6 frames |
| C | 118-141 | 8 | When does E1 switch to E4 and then back to E3? | 118.0-141.0 s, 8 frames |
| D | 165-176.6 | 5 | When does E1 stop painting E2 and put E3 on E5? | 165.0-176.6 s, 5 frames |

**Frames shown (24):** 0, 2.4, 4.8, 7.2, 9.6, 12, 14.4, 16.8, 19.2, 21.6, 24, 118, 121.2, 124.6, 127.8, 131.2, 134.4, 137.8, 141, 165, 168, 170.8, 173.6, 176.6 s  (reported back: 24; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 standing on E9; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E3 on E5; E6 on E8; E4 on E6 | - | - |
| 2.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 | E1 standing on E8; E8 on E9; E7 on E8; E5 on E7; E3 on E5; E6 on E8 | E1 holding E4 | - |
| 4.8 | E1 E2 E3 E4 E5 E7 E8 E9 | E8 on E9; E7 on E8; E5 on E7; E3 on E5 | E1 holding E4; E1 painting E2 | - |
| 7.2 | E1 E2 E3 E4 E5 E7 E8 E9 | E8 on E9; E7 on E8; E5 on E7; E3 on E5 | E1 holding E4; E1 painting E2; E1 touching E2 | - |
| 9.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 | E8 on E9; E7 on E8; E5 on E7; E3 on E5; E6 on E8 | E1 holding E4; E1 painting E2; E1 touching E2 | - |
| 12.0 | E1 E2 E3 E4 E5 E7 E8 E9 | E8 on E9; E7 on E8; E5 on E7; E3 on E5 | E1 holding E4; E1 painting E2; E1 touching E2 | - |
| 14.4 | E1 E2 E4 E8 E9 | E8 on E9 | E1 holding E4; E1 painting E2; E1 touching E2 | - |
| 16.8 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 standing on E8; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E3 on E5; E6 on E8 | E1 holding E4; E1 painting E2 | - |
| 19.2 | E1 E2 E3 E5 E7 E8 E9 E10 | E1 standing on E8; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7 | E1 holding E3; E1 painting E2; E1 touching E2 | - |
| 21.6 | E1 E2 E3 E9 | - | E1 holding E3; E1 painting E2; E1 touching E2 | - |
| 24.0 | E1 E2 E3 E5 E6 E7 E8 E9 | E8 on E9; E7 on E8; E5 on E7; E6 on E8 | E1 holding E3; E1 painting E2; E1 touching E2 | - |
| 118.0 | E1 E2 E3 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E6 on E8 | E1 holding E3; E1 painting E2 | - |
| 121.2 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E3 on E5; E6 on E8 | E1 holding E4 | - |
| 124.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E3 on E5; E6 on E8 | E1 holding E4; E1 painting E2; E1 touching E2 | - |
| 127.8 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E3 on E5; E6 on E8 | E1 holding E4; E1 painting E2; E1 touching E2 | - |
| 131.2 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E4 on E6 | E1 holding E3 | - |
| 134.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E4 on E6 | E1 holding E3; E1 painting E2 | - |
| 137.8 | E1 E2 E3 E4 E5 E6 E7 E8 E9 | E1 sitting on E7; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E4 on E6 | E1 holding E3; E1 painting E2 | - |
| 141.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 | E1 sitting on E7; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E4 on E6 | E1 holding E3; E1 painting E2 | - |
| 165.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E4 on E6 | E1 holding E3; E1 painting E2 | - |
| 168.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 | E1 sitting on E7; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E4 on E6 | E1 holding E3; E1 painting E2 | - |
| 170.8 | E1 E2 E3 E4 E5 E6 E7 E8 E9 | E1 sitting on E7; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E4 on E6 | E1 holding E3; E1 painting E2 | - |
| 173.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E4 on E6 | E1 holding E3; E1 painting E2 | - |
| 176.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E3 on E5; E6 on E8; E4 on E6 | - | - |

**Next move:** look: Check when E1 transitions from standing on E8 to sitting on E7/E8 between 70 and 106 s.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) standing on E9 (floor) | state | 0; 11.8; 23.6; 35.4, 47, 58.8 | 0-1.2 (start/end rough); 10.7-11.9 (start/end rough); 22.6-23.8 (confirmed); 29.7-64.7 (start/end rough) |
| R2 | E10 (glasses) hanging from E1 (adult) | state | 0, 16.8, 19.2, 82.4, 94.2, 106, 117.8, 118, 121.2, 124.6, 127.8, 129.6, 131.2, 134.4, 141.2, 153, 164.8, 165, 173.6, 176.6 | 0-176.8 (confirmed) |
| R3 | E8 (cloth) on E9 (floor) | state | 0, 2.4, 4.8, 7.2, 9.6, 11.8, 12, 14.4, 16.8, 19.2, 23.6, 24, 35.4, 47, 58.8, 70.6, 82.4, 94.2, 106, 117.8, 118, 121.2, 124.6, 127.8, 129.6, 131.2, 134.4, 137.8, 141, 141.2, 153, 164.8, 165, 168, 170.8, 173.6, 176.6 | 0-176.8 (confirmed) |
| R4 | E7 (mat) on E8 (cloth) | state | 0, 2.4, 4.8, 7.2, 9.6, 11.8, 12, 16.8, 19.2, 23.6, 24, 35.4, 58.8, 70.6, 82.4, 94.2, 106, 117.8, 118, 121.2, 124.6, 127.8, 129.6, 131.2, 134.4, 137.8, 141, 141.2, 153, 164.8, 165, 168, 170.8, 173.6, 176.6 | 0-176.8 (confirmed) |
| R5 | E5 (can) on E7 (mat) | state | 0, 2.4, 4.8, 7.2, 9.6, 11.8, 12, 16.8, 19.2, 24, 70.6, 82.4, 94.2, 106, 117.8, 118, 121.2, 124.6, 127.8, 129.6, 131.2, 134.4, 137.8, 141, 141.2, 153, 164.8, 165, 168, 170.8, 173.6, 176.6 | 0-176.8 (confirmed) |
| R6 | E3 (brush) on E5 (can) | state | 0, 2.4, 4.8, 7.2, 9.6, 12, 16.8; 121.2, 124.6, 127.8, 129.6; 176.6 | 0-18 (start/end rough); 119.6-130.4 (start/end rough); 175.1-176.8 (start/end rough) |
| R7 | E6 (tray) on E8 (cloth) | state | 0, 2.4, 9.6, 16.8, 24, 82.4, 94.2, 106, 117.8, 118, 121.2, 124.6, 127.8, 129.6, 131.2, 134.4, 137.8, 141, 141.2, 153, 164.8, 165, 168, 170.8, 173.6, 176.6 | 0-176.8 (confirmed) |
| R8 | E1 (adult) holding E4 (others) | action | 2.4, 4.8, 7.2, 9.6, 11.8, 12, 14.4, 16.8; 121.2; 124.6; 127.8, 129.6 | 1.2-74 (start/end rough); 119.6-126.2 (seen once); 122.9-127.9 (seen once); 126.2-130.4 (start/end rough) |
| R9 | E1 (adult) touching E2 (door) | action | 7.2, 9.6, 11.8, 12, 14.4; 19.2, 21.6, 23.6, 24; 35.4; 47; 58.8; 82.4; 94.2; 124.6; 127.8, 129.6 | 6-15.6 (start/end rough); 18-47.3 (start/end rough); 26.1-53 (seen once); 31.9-58.8 (seen once); 37.8-64.7 (seen once); 76.5-94.2 (seen once); 82.4-100.1 (seen once); 122.9-127.9 (seen once); 124.5-130.4 (start/end rough) |
| R10 | E1 (adult) painting E2 (door) | action | 4.8, 7.2, 9.6, 11.8, 12, 14.4, 16.8, 19.2, 21.6, 23.6, 24; 35.4; 47; 58.8; 70.6; 82.4; 94.2; 118; 124.6; 127.8, 129.6; 134.4; 137.8; 141, 141.2; 153; 164.8, 165, 168, 170.8, 173.6 | 3.6-65 (start/end rough); 18.9-70.7 (seen once); 24.7-76.5 (seen once); 30.6-82.4 (seen once); 36.5-88.3 (seen once); 42.4-94.2 (seen once); 48.3-100.1 (seen once); 117.9-119.6 (seen once); 122.9-127.9 (seen once); 124.5-130.4 (start/end rough); 132.8-155.5 (seen once); 134.5-157.2 (seen once); 136.1-158.9 (start/end rough); 142.1-164.8 (seen once); 148-175.1 (start/end rough) |
| R11 | E1 (adult) holding E3 (brush) | action | 19.2, 21.6, 23.6, 24; 35.4; 47; 58.8; 70.6; 82.4; 94.2; 106; 117.8, 118; 131.2; 134.4; 137.8; 141, 141.2; 153; 164.8, 165, 168, 170.8, 173.6 | 18-72.6 (start/end rough); 26.1-78.3 (seen once); 31.9-84.1 (seen once); 37.8-90 (seen once); 43.7-95.9 (seen once); 49.6-101.8 (seen once); 55.5-107.7 (seen once); 61.4-113.6 (seen once); 67.3-119.6 (start/end rough); 130.4-153.9 (seen once); 132-155.5 (seen once); 133.7-157.2 (seen once); 135.3-158.9 (start/end rough); 141.3-164.8 (seen once); 147.2-175.1 (start/end rough) |
| R12 | E1 (adult) standing on E8 (cloth) | state | 2.4; 16.8, 19.2; 70.6 | 1.2-3.6 (start/end rough); 15.6-21.4 (start/end rough); 64.7-76.5 (start/end rough) |
| R13 | E1 (adult) sitting on E8 (cloth) | state | 94.2 | 88.3-100.1 (start/end rough) |
| R14 | E1 (adult) sitting on E7 (mat) | state | 106, 117.8, 118, 121.2, 124.6, 127.8, 129.6, 131.2, 134.4, 137.8, 141, 141.2, 153, 164.8, 165, 168, 170.8, 173.6, 176.6 | 100.1-176.8 (start/end rough) |
| R15 | E4 (others) on E6 (tray) | state | 0; 131.2, 134.4, 137.8, 141, 141.2, 153, 164.8, 165, 168, 170.8, 173.6, 176.6 | 0-1.2 (start/end rough); 130.4-176.8 (confirmed) |

**Still open:** R1 0-0 s (start/end rough); R1 11.8-11.8 s (start/end rough); R1 35.4-58.8 s (start/end rough); R6 0-16.8 s (start/end rough); R6 121.2-129.6 s (start/end rough); R6 176.6-176.6 s (start/end rough); R8 2.4-16.8 s (start/end rough); R8 121.2-121.2 s (seen once); R8 124.6-124.6 s (seen once); R8 127.8-129.6 s (start/end rough); R9 7.2-14.4 s (start/end rough); R9 19.2-24 s (start/end rough); R9 35.4-35.4 s (seen once); R9 47-47 s (seen once); R9 58.8-58.8 s (seen once); R9 82.4-82.4 s (seen once); R9 94.2-94.2 s (seen once); R9 124.6-124.6 s (seen once); R9 127.8-129.6 s (start/end rough); R10 4.8-24 s (start/end rough); R10 35.4-35.4 s (seen once); R10 47-47 s (seen once); R10 58.8-58.8 s (seen once); R10 70.6-70.6 s (seen once); R10 82.4-82.4 s (seen once); R10 94.2-94.2 s (seen once); R10 118-118 s (seen once); R10 124.6-124.6 s (seen once); R10 127.8-129.6 s (start/end rough); R10 134.4-134.4 s (seen once); R10 137.8-137.8 s (seen once); R10 141-141.2 s (start/end rough); R10 153-153 s (seen once); R10 164.8-173.6 s (start/end rough); R11 19.2-24 s (start/end rough); R11 35.4-35.4 s (seen once); R11 47-47 s (seen once); R11 58.8-58.8 s (seen once); R11 70.6-70.6 s (seen once); R11 82.4-82.4 s (seen once); R11 94.2-94.2 s (seen once); R11 106-106 s (seen once); R11 117.8-118 s (start/end rough); R11 131.2-131.2 s (seen once); R11 134.4-134.4 s (seen once); R11 137.8-137.8 s (seen once); R11 141-141.2 s (start/end rough); R11 153-153 s (seen once); R11 164.8-173.6 s (start/end rough); R12 2.4-2.4 s (start/end rough); R12 16.8-19.2 s (start/end rough); R12 70.6-70.6 s (start/end rough); R13 94.2-94.2 s (start/end rough); R14 106-176.6 s (start/end rough); R15 0-0 s (start/end rough)

**Budget after:** 2 look(s) and 32 frame(s) left

## Look 3 (look)

**Why this look:** Check when E1 transitions from standing on E8 to sitting on E7/E8 between 70 and 106 s.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 70-106 | 6 | When does E1 stop standing on E8 and start sitting on E7/E8? | 70.0-106.0 s, 6 frames |

**Frames shown (6):** 70, 77.2, 84.4, 91.6, 98.8, 106 s  (reported back: 6; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 70.0 | E1 E2 E3 E5 E6 E7 E8 E9 E10 | E1 standing on E8; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E6 on E8 | E1 holding E3; E1 painting E2; E1 touching E2 | - |
| 77.2 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E1 sitting on E8; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E6 on E8; E4 on E6 | E1 holding E3; E1 painting E2; E1 touching E2 | - |
| 84.4 | E1 E2 E3 E5 E6 E7 E8 E9 | E8 on E9; E7 on E8; E5 on E7; E6 on E8 | E1 holding E3; E1 touching E2 | E1 sitting on E7; E1 sitting on E8; E1 painting E2 |
| 91.6 | E1 E2 E3 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E1 sitting on E8; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E6 on E8 | E1 holding E3; E1 painting E2; E1 touching E2 | - |
| 98.8 | E1 E2 E3 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E1 sitting on E8; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E6 on E8 | E1 holding E3 | - |
| 106.0 | E1 E2 E3 E5 E6 E7 E8 E9 E10 | E1 sitting on E7; E1 sitting on E8; E10 hanging from E1; E8 on E9; E7 on E8; E5 on E7; E6 on E8 | E1 holding E3 | - |

**Next move:** answer: The transition from standing on E8 to sitting on E7/E8 is resolved (between 70.0 s and 77.2 s), and the main states and actions across the video are well-covered.

**Notebook after look 3:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) standing on E9 (floor) | state | 0; 11.8; 23.6; 35.4, 47, 58.8 | 0-1.2 (start/end rough); 10.7-11.9 (start/end rough); 22.6-23.8 (confirmed); 29.7-64.4 (start/end rough) |
| R2 | E10 (glasses) hanging from E1 (adult) | state | 0, 16.8, 19.2, 70, 77.2, 82.4, 91.6, 94.2, 98.8, 106, 117.8, 118, 121.2, 124.6, 127.8, 129.6, 131.2, 134.4, 141.2, 153, 164.8, 165, 173.6, 176.6 | 0-176.8 (confirmed) |
| R3 | E8 (cloth) on E9 (floor) | state | 0, 2.4, 4.8, 7.2, 9.6, 11.8, 12, 14.4, 16.8, 19.2, 23.6, 24, 35.4, 47, 58.8, 70, 70.6, 77.2, 82.4, 84.4, 91.6, 94.2, 98.8, 106, 117.8, 118, 121.2, 124.6, 127.8, 129.6, 131.2, 134.4, 137.8, 141, 141.2, 153, 164.8, 165, 168, 170.8, 173.6, 176.6 | 0-176.8 (confirmed) |
| R4 | E7 (mat) on E8 (cloth) | state | 0, 2.4, 4.8, 7.2, 9.6, 11.8, 12, 16.8, 19.2, 23.6, 24, 35.4, 58.8, 70, 70.6, 77.2, 82.4, 84.4, 91.6, 94.2, 98.8, 106, 117.8, 118, 121.2, 124.6, 127.8, 129.6, 131.2, 134.4, 137.8, 141, 141.2, 153, 164.8, 165, 168, 170.8, 173.6, 176.6 | 0-176.8 (confirmed) |
| R5 | E5 (can) on E7 (mat) | state | 0, 2.4, 4.8, 7.2, 9.6, 11.8, 12, 16.8, 19.2, 24, 70, 70.6, 77.2, 82.4, 84.4, 91.6, 94.2, 98.8, 106, 117.8, 118, 121.2, 124.6, 127.8, 129.6, 131.2, 134.4, 137.8, 141, 141.2, 153, 164.8, 165, 168, 170.8, 173.6, 176.6 | 0-176.8 (confirmed) |
| R6 | E3 (brush) on E5 (can) | state | 0, 2.4, 4.8, 7.2, 9.6, 12, 16.8; 121.2, 124.6, 127.8, 129.6; 176.6 | 0-18 (start/end rough); 119.6-130.4 (start/end rough); 175.1-176.8 (start/end rough) |
| R7 | E6 (tray) on E8 (cloth) | state | 0, 2.4, 9.6, 16.8, 24, 70, 77.2, 82.4, 84.4, 91.6, 94.2, 98.8, 106, 117.8, 118, 121.2, 124.6, 127.8, 129.6, 131.2, 134.4, 137.8, 141, 141.2, 153, 164.8, 165, 168, 170.8, 173.6, 176.6 | 0-176.8 (confirmed) |
| R8 | E1 (adult) holding E4 (others) | action | 2.4, 4.8, 7.2, 9.6, 11.8, 12, 14.4, 16.8; 121.2; 124.6; 127.8, 129.6 | 1.2-47 (start/end rough); 99.2-126.2 (seen once); 100.9-127.9 (seen once); 102.5-130.4 (start/end rough) |
| R9 | E1 (adult) touching E2 (door) | action | 7.2, 9.6, 11.8, 12, 14.4; 19.2, 21.6, 23.6, 24; 35.4; 47; 58.8; 70; 77.2; 82.4, 84.4; 91.6, 94.2; 124.6; 127.8, 129.6 | 6-15.6 (start/end rough); 18-47.3 (start/end rough); 26.1-53 (seen once); 31.9-58.8 (seen once); 37.8-64.7 (seen once); 43.4-70.3 (seen once); 73.9-88 (seen once); 76.5-91.6 (start/end rough); 81.1-96.5 (start/end rough); 122.9-127.9 (seen once); 124.5-130.4 (start/end rough) |
| R10 | E1 (adult) painting E2 (door) | action | 4.8, 7.2, 9.6, 11.8, 12, 14.4, 16.8, 19.2, 21.6, 23.6, 24; 35.4; 47; 58.8; 70, 70.6; 77.2; 82.4; 91.6, 94.2; 118; 124.6; 127.8, 129.6; 134.4; 137.8; 141, 141.2; 153; 164.8, 165, 168, 170.8, 173.6 | 3.6-61.4 (start/end rough); 18.9-67.1 (seen once); 24.7-72.9 (seen once); 30.6-78.8 (seen once); 36.2-84.7 (start/end rough); 39.8-88 (seen once); 42.4-90.6 (seen once); 47-96.5 (start/end rough); 117.9-119.6 (seen once); 122.9-127.9 (seen once); 124.5-130.4 (start/end rough); 132.8-155.5 (seen once); 134.5-157.2 (seen once); 136.1-158.9 (start/end rough); 142.1-164.8 (seen once); 148-175.1 (start/end rough) |
| R11 | E1 (adult) holding E3 (brush) | action | 19.2, 21.6, 23.6, 24; 35.4; 47; 58.8; 70, 70.6; 77.2; 82.4, 84.4; 91.6, 94.2; 98.8; 106; 117.8, 118; 131.2; 134.4; 137.8; 141, 141.2; 153; 164.8, 165, 168, 170.8, 173.6 | 18-72.6 (start/end rough); 26.1-78.3 (seen once); 31.9-84.1 (seen once); 37.8-90 (seen once); 43.4-95.9 (start/end rough); 47-99.2 (seen once); 49.6-102.8 (start/end rough); 54.2-107.7 (start/end rough); 57.8-110 (seen once); 61.4-113.6 (seen once); 67.3-119.6 (start/end rough); 130.4-153.9 (seen once); 132-155.5 (seen once); 133.7-157.2 (seen once); 135.3-158.9 (start/end rough); 141.3-164.8 (seen once); 147.2-175.1 (start/end rough) |
| R12 | E1 (adult) standing on E8 (cloth) | state | 2.4; 16.8, 19.2; 70, 70.6 | 1.2-3.6 (start/end rough); 15.6-21.4 (start/end rough); 64.4-73.9 (start/end rough) |
| R13 | E1 (adult) sitting on E8 (cloth) | state | 77.2; 91.6, 94.2, 98.8, 106 | 73.9-79.8 (start/end rough); 87-111.9 (start/end rough) |
| R14 | E1 (adult) sitting on E7 (mat) | state | 77.2; 91.6; 98.8, 106, 117.8, 118, 121.2, 124.6, 127.8, 129.6, 131.2, 134.4, 137.8, 141, 141.2, 153, 164.8, 165, 168, 170.8, 173.6, 176.6 | 73.9-79.8 (start/end rough); 87-92.9 (start/end rough); 96.5-176.8 (start/end rough) |
| R15 | E4 (others) on E6 (tray) | state | 0; 77.2; 131.2, 134.4, 137.8, 141, 141.2, 153, 164.8, 165, 168, 170.8, 173.6, 176.6 | 0-1.2 (start/end rough); 47-99.2 (start/end rough); 130.4-176.8 (confirmed) |

**Still open:** R1 0-0 s (start/end rough); R1 11.8-11.8 s (start/end rough); R1 35.4-58.8 s (start/end rough); R6 0-16.8 s (start/end rough); R6 121.2-129.6 s (start/end rough); R6 176.6-176.6 s (start/end rough); R8 2.4-16.8 s (start/end rough); R8 121.2-121.2 s (seen once); R8 124.6-124.6 s (seen once); R8 127.8-129.6 s (start/end rough); R9 7.2-14.4 s (start/end rough); R9 19.2-24 s (start/end rough); R9 35.4-35.4 s (seen once); R9 47-47 s (seen once); R9 58.8-58.8 s (seen once); R9 70-70 s (seen once); R9 77.2-77.2 s (seen once); R9 82.4-84.4 s (start/end rough); R9 91.6-94.2 s (start/end rough); R9 124.6-124.6 s (seen once); R9 127.8-129.6 s (start/end rough); R10 4.8-24 s (start/end rough); R10 35.4-35.4 s (seen once); R10 47-47 s (seen once); R10 58.8-58.8 s (seen once); R10 70-70.6 s (start/end rough); R10 77.2-77.2 s (seen once); R10 82.4-82.4 s (seen once); R10 91.6-94.2 s (start/end rough); R10 118-118 s (seen once); R10 124.6-124.6 s (seen once); R10 127.8-129.6 s (start/end rough); R10 134.4-134.4 s (seen once); R10 137.8-137.8 s (seen once); R10 141-141.2 s (start/end rough); R10 153-153 s (seen once); R10 164.8-173.6 s (start/end rough); R11 19.2-24 s (start/end rough); R11 35.4-35.4 s (seen once); R11 47-47 s (seen once); R11 58.8-58.8 s (seen once); R11 70-70.6 s (start/end rough); R11 77.2-77.2 s (seen once); R11 82.4-84.4 s (start/end rough); R11 91.6-94.2 s (start/end rough); R11 98.8-98.8 s (seen once); R11 106-106 s (seen once); R11 117.8-118 s (start/end rough); R11 131.2-131.2 s (seen once); R11 134.4-134.4 s (seen once); R11 137.8-137.8 s (seen once); R11 141-141.2 s (start/end rough); R11 153-153 s (seen once); R11 164.8-173.6 s (start/end rough); R12 2.4-2.4 s (start/end rough); R12 16.8-19.2 s (start/end rough); R12 70-70.6 s (start/end rough); R13 77.2-77.2 s (start/end rough); R13 91.6-106 s (start/end rough); R14 77.2-77.2 s (start/end rough); R14 91.6-91.6 s (start/end rough); R14 98.8-176.6 s (start/end rough); R15 0-0 s (start/end rough); R15 77.2-77.2 s (start/end rough)

**Budget after:** 1 look(s) and 26 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| adult **standing on** floor | 0-1.2, 10.7-11.9, 22.6-23.8, 29.7-64.4 |
| glasses **hanging from** adult | 0-176.8 |
| cloth **on** floor | 0-176.8 |
| mat **on** cloth | 0-176.8 |
| can **on** mat | 0-176.8 |
| brush **on** can | 0-18, 119.6-130.4, 175.1-176.8 |
| tray **on** cloth | 0-176.8 |
| adult **holding** others | 1.2-47, 99.2-130.4 |
| adult **touching** door | 6-15.6, 18-70.3, 73.9-96.5, 122.9-130.4 |
| adult **painting** door | 3.6-96.5, 117.9-119.6, 122.9-130.4, 132.8-175.1 |
| adult **holding** brush | 18-119.6, 130.4-175.1 |
| adult **standing on** cloth | 1.2-3.6, 15.6-21.4, 64.4-73.9 |
| adult **sitting on** cloth | 73.9-79.8, 87-111.9 |
| adult **sitting on** mat | 73.9-79.8, 87-92.9, 96.5-176.8 |
| others **on** tray | 0-1.2, 47-99.2, 130.4-176.8 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| adult **holding** brush | 1.4-17.8, 120.6-131 | adult **holding** brush | 18-119.6, 130.4-175.1 | same | same | same | 0.00 | no |
| adult **holding** door | 3.6-97.2, 123-130.6 | adult **touching** door | 6-15.6, 18-70.3, 73.9-96.5, 122.9-130.4 | same | close | same | 0.91 | yes |
| adult **brushing** door | 4.6-17.2, 19.4-38.6, 41-71.4, 74.8-98, 99.4-119.4, 123-130.4, 132.6-174.4 | adult **painting** door | 3.6-96.5, 117.9-119.6, 122.9-130.4, 132.8-175.1 | same | close | same | 0.82 | yes |
| brush **in** can | 39.2-40.6, 73.2-74.2, 98.2-98.8, 131.8-132.6 | brush **on** can | 0-18, 119.6-130.4, 175.1-176.8 | same | different | same | 0.00 | no |
| adult **holding** brush | 18.4-120.6, 130.8-175.8 | adult **holding** brush | 18-119.6, 130.4-175.1 | same | same | same | 0.98 | yes |
| can **on** mat | 0-176.8 | can **on** mat | 0-176.8 | same | same | same | 1.00 | yes |
| mat **on** ground | 0-176.8 | cloth **on** floor | 0-176.8 | close | same | close | 1.00 | yes |
| adult **sitting on** mat | 0-176.8 | adult **sitting on** mat | 73.9-79.8, 87-92.9, 96.5-176.8 | same | same | same | 0.52 | yes |

**Right: 6 of 8.** Written but matching no human relation (9): adult standing on floor (0-1.2, 10.7-11.9, 22.6-23.8, 29.7-64.4); glasses hanging from adult (0-176.8); mat on cloth (0-176.8); brush on can (0-18, 119.6-130.4, 175.1-176.8); tray on cloth (0-176.8); adult holding others (1.2-47, 99.2-130.4); adult standing on cloth (1.2-3.6, 15.6-21.4, 64.4-73.9); adult sitting on cloth (73.9-79.8, 87-111.9); others on tray (0-1.2, 47-99.2, 130.4-176.8)
