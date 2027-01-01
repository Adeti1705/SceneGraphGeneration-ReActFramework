# Video P18_12 (epic_kitchen, 208.0 s): every step of version 7

**Looks used:** 3 of 4  |  **frames:** 60 of 72  |  **model calls:** 3  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 50.0%, precision 17.4%; exact words: recall 43.8%  |  **version 5 on this video:** lenient recall 6.2%, precision 4.0%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 3 73 83 97 127 132 139 152 158 161 185 191 194 201
- weak peaks (s): 44 105 147 206
- quiet stretches: 25-42 s, 59-67 s, 86-94 s, 168-181 s
- scene cuts (s): 3 4 83 85 97 98 132 140 147 152 153 159 162 185 186 192 194 195 202 206

## Step 2. The code prepares the start

- backbone frames (s): 0, 13.85, 27.71, 41.56, 55.41, 69.27, 83.12, 96.97, 110.83, 124.68, 138.53, 152.39, 166.24, 180.09, 193.95, 207.8
- budget: 4 looks and 72 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (16):** 0, 13.8, 27.8, 41.6, 55.4, 69.2, 83.2, 97, 110.8, 124.6, 138.6, 152.4, 166.2, 180, 194, 207.8 s  (reported back: 16; reply parsed: True)

**New entities:** E1 = adult (person whose hands and arms are visible); E2 = sink (stainless steel kitchen sink); E3 = countertop (dark granite kitchen countertop); E4 = bowl (yellow plastic bowl); E5 = plate (white ceramic plate); E6 = knife (metal knife with black handle); E7 = fork (metal fork); E8 = sponge (green kitchen sponge); E9 = bottle (clear and green dish soap bottle); E10 = rack (wire dish rack on patterned mat); E11 = faucet (silver kitchen faucet); E12 = fridge (white refrigerator); E13 = floor (wooden and tiled kitchen floor); E14 = cabinet (white kitchen cabinet under countertop); E15 = others (metal sink drain strainer); E16 = glass (clear drinking glass); E17 = stove (white kitchen stove); E18 = teapot (black kettle on stove); E19 = towel (striped kitchen towel)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 E12 E13 E14 | E2 in E3; E12 next to E14; E14 on E13; E12 on E13 | E1 holding E4 | - |
| 13.8 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E16 | E2 in E3; E4 in E2; E5 in E2; E6 on E5; E8 on E2; E9 on E3; E10 on E3; E16 in E10 | E1 holding E6; E1 cleaning E5 | - |
| 27.8 | E1 E2 E3 E4 E5 E6 E7 E9 E10 E11 E16 | E2 in E3; E5 in E2; E6 on E5; E7 on E5; E9 on E3; E10 on E3; E16 in E10 | E1 holding E4; E1 cleaning E4 | - |
| 41.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E16 | E2 in E3; E5 in E2; E6 on E5; E7 on E5; E9 on E3; E10 on E3; E16 in E10 | E1 holding E4; E1 holding E8; E1 cleaning E4 | - |
| 55.4 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E16 | E2 in E3; E5 in E2; E6 on E5; E8 on E2; E9 on E3; E10 on E3; E16 in E10 | E1 holding E4; E1 cleaning E4 | - |
| 69.2 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E16 | E2 in E3; E5 in E2; E6 on E5; E8 on E2; E9 on E3; E10 on E3; E16 in E10 | E1 holding E4; E1 cleaning E4 | - |
| 83.2 | E1 E2 E3 E4 E5 E7 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E5 in E2; E7 on E5; E9 on E3; E10 on E3; E16 in E10 | E1 holding E8; E1 cleaning E5 | - |
| 97.0 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E5 in E2; E6 in E10; E8 on E2; E9 on E3; E10 on E3; E16 in E10 | E1 touching E5 | - |
| 110.8 | E1 E2 E3 E4 E5 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E9 on E3; E10 on E3; E16 in E10 | E1 holding E5; E1 holding E8; E1 cleaning E5 | - |
| 124.6 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E6 in E10; E8 on E2; E9 on E3; E10 on E3; E16 in E10 | E1 holding E5; E1 cleaning E5 | - |
| 138.6 | E1 E2 E3 E8 E15 | E2 in E3; E8 on E2 | E1 holding E15 | - |
| 152.4 | E1 E2 E3 E13 E14 E15 | E2 in E3; E14 on E13 | E1 holding E15; E1 opening E14 | - |
| 166.2 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E5 in E10; E6 in E10; E7 in E10; E8 on E2; E10 on E3; E16 in E10 | E1 holding E9 | - |
| 180.0 | E1 E2 E3 E4 E5 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E5 in E10; E8 on E2; E9 on E3; E10 on E3; E16 in E10 | E1 cleaning E1 | - |
| 194.0 | E1 E2 E3 E4 E5 E6 E10 E16 E17 | E2 in E3; E4 in E10; E5 in E10; E6 in E10; E10 on E3; E16 in E10 | - | - |
| 207.8 | E2 E3 E4 E5 E6 E10 E13 E14 E16 E17 E18 E19 | E2 in E3; E4 in E10; E5 in E10; E6 in E10; E10 on E3; E14 on E13; E16 in E10; E18 on E17; E19 hanging from E17 | - | - |

**Next move:** look: Check transitions around strong peaks where dishes are swapped, strainer is handled, cabinet is opened, and soap/handwashing happens.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E2 (sink) in E3 (countertop) | state | 0, 13.8, 27.8, 41.6, 55.4, 69.2, 83.2, 97, 110.8, 124.6, 138.6, 152.4, 166.2, 180, 194, 207.8 | 0-208 (confirmed) |
| R2 | E12 (fridge) next to E14 (cabinet) | state | 0 | 0-6.9 (start/end rough) |
| R3 | E14 (cabinet) on E13 (floor) | state | 0, 152.4, 207.8 | 0-208 (confirmed) |
| R4 | E12 (fridge) on E13 (floor) | state | 0 | 0-6.9 (start/end rough) |
| R5 | E1 (adult) holding E4 (bowl) | action | 0; 27.8; 41.6; 55.4; 69.2 | 0-6.9 (seen once); 20.8-55.5 (seen once); 27.7-62.4 (seen once); 34.6-69.3 (seen once); 41.5-76.2 (seen once) |
| R6 | E4 (bowl) in E2 (sink) | state | 13.8 | 6.9-20.8 (start/end rough) |
| R7 | E5 (plate) in E2 (sink) | state | 13.8, 27.8, 41.6, 55.4, 69.2, 83.2, 97 | 6.9-103.9 (start/end rough) |
| R8 | E6 (knife) on E5 (plate) | state | 13.8, 27.8, 41.6, 55.4, 69.2 | 6.9-83.1 (start/end rough) |
| R9 | E8 (sponge) on E2 (sink) | state | 13.8; 55.4, 69.2; 97; 124.6, 138.6, 166.2, 180 | 6.9-27.7 (start/end rough); 48.5-76.2 (start/end rough); 90.1-103.9 (start/end rough); 117.7-187 (start/end rough) |
| R10 | E9 (bottle) on E3 (countertop) | state | 13.8, 27.8, 41.6, 55.4, 69.2, 83.2, 97, 110.8, 124.6; 180 | 6.9-145.4 (start/end rough); 173.1-187 (start/end rough) |
| R11 | E10 (rack) on E3 (countertop) | state | 13.8, 27.8, 41.6, 55.4, 69.2, 83.2, 97, 110.8, 124.6, 166.2, 180, 194, 207.8 | 6.9-208 (start/end rough) |
| R12 | E16 (glass) in E10 (rack) | state | 13.8, 27.8, 41.6, 55.4, 69.2, 83.2, 97, 110.8, 124.6, 166.2, 180, 194, 207.8 | 6.9-208 (start/end rough) |
| R13 | E1 (adult) holding E6 (knife) | action | 13.8 | 6.9-20.8 (seen once) |
| R14 | E1 (adult) cleaning E5 (plate) | action | 13.8; 83.2; 110.8; 124.6 | 6.9-20.8 (seen once); 76.2-90.1 (seen once); 103.9-138.5 (seen once); 110.8-145.4 (seen once) |
| R15 | E7 (fork) on E5 (plate) | state | 27.8, 41.6, 83.2 | 20.8-124.7 (start/end rough) |
| R16 | E1 (adult) cleaning E4 (bowl) | action | 27.8; 41.6; 55.4; 69.2 | 20.8-55.5 (seen once); 27.7-62.4 (seen once); 34.6-69.3 (seen once); 41.5-76.2 (seen once) |
| R17 | E1 (adult) holding E8 (sponge) | action | 41.6; 83.2; 110.8 | 27.7-48.5 (seen once); 76.2-90.1 (seen once); 103.9-117.7 (seen once) |
| R18 | E4 (bowl) in E10 (rack) | state | 83.2, 97, 110.8, 124.6, 166.2, 180, 194, 207.8 | 76.2-208 (start/end rough) |
| R19 | E6 (knife) in E10 (rack) | state | 97, 124.6, 166.2, 194, 207.8 | 83.1-208 (start/end rough) |
| R20 | E1 (adult) touching E5 (plate) | action | 97 | 90.1-103.9 (seen once) |
| R21 | E1 (adult) holding E5 (plate) | action | 110.8; 124.6 | 103.9-138.5 (seen once); 110.8-145.4 (seen once) |
| R22 | E1 (adult) holding E15 (others) | action | 138.6; 152.4 | 131.6-145.5 (seen once); 145.5-159.3 (seen once) |
| R23 | E1 (adult) opening E14 (cabinet) | action | 152.4 | 76.2-159.3 (seen once) |
| R24 | E5 (plate) in E10 (rack) | state | 166.2, 180, 194, 207.8 | 145.4-208 (start/end rough) |
| R25 | E7 (fork) in E10 (rack) | state | 166.2 | 124.7-173.1 (start/end rough) |
| R26 | E1 (adult) holding E9 (bottle) | action | 166.2 | 145.4-173.1 (seen once) |
| R27 | E1 (adult) cleaning E1 (adult) | action | 180 | 173.1-187 (seen once) |
| R28 | E18 (teapot) on E17 (stove) | state | 207.8 | 200.9-208 (start/end rough) |
| R29 | E19 (towel) hanging from E17 (stove) | state | 207.8 | 200.9-208 (start/end rough) |

**Still open:** R2 0-0 s (start/end rough); R4 0-0 s (start/end rough); R5 0-0 s (seen once); R5 27.8-27.8 s (seen once); R5 41.6-41.6 s (seen once); R5 55.4-55.4 s (seen once); R5 69.2-69.2 s (seen once); R6 13.8-13.8 s (start/end rough); R7 13.8-97 s (start/end rough); R8 13.8-69.2 s (start/end rough); R9 13.8-13.8 s (start/end rough); R9 55.4-69.2 s (start/end rough); R9 97-97 s (start/end rough); R9 124.6-180 s (start/end rough); R10 13.8-124.6 s (start/end rough); R10 180-180 s (start/end rough); R11 13.8-207.8 s (start/end rough); R12 13.8-207.8 s (start/end rough); R13 13.8-13.8 s (seen once); R14 13.8-13.8 s (seen once); R14 83.2-83.2 s (seen once); R14 110.8-110.8 s (seen once); R14 124.6-124.6 s (seen once); R15 27.8-83.2 s (start/end rough); R16 27.8-27.8 s (seen once); R16 41.6-41.6 s (seen once); R16 55.4-55.4 s (seen once); R16 69.2-69.2 s (seen once); R17 41.6-41.6 s (seen once); R17 83.2-83.2 s (seen once); R17 110.8-110.8 s (seen once); R18 83.2-207.8 s (start/end rough); R19 97-207.8 s (start/end rough); R20 97-97 s (seen once); R21 110.8-110.8 s (seen once); R21 124.6-124.6 s (seen once); R22 138.6-138.6 s (seen once); R22 152.4-152.4 s (seen once); R23 152.4-152.4 s (seen once); R24 166.2-207.8 s (start/end rough); R25 166.2-166.2 s (start/end rough); R26 166.2-166.2 s (seen once); R27 180-180 s (seen once); R28 207.8-207.8 s (start/end rough); R29 207.8-207.8 s (start/end rough)

**Budget after:** 3 look(s) and 56 frame(s) left

## Look 2 (look)

**Why this look:** Check transitions around strong peaks where dishes are swapped, strainer is handled, cabinet is opened, and soap/handwashing happens.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 13-22 | 5 | When does E1 stop holding E6 and start holding/cleaning E4? | 13.0-22.0 s, 5 frames |
| B | 70-80 | 5 | When does E1 put E4 in E10 and start cleaning E5? | 70.0-80.0 s, 5 frames |
| C | 125-139 | 6 | When does E1 finish cleaning E5 and pick up E15? | 125.0-139.0 s, 6 frames |
| D | 152-167 | 6 | When does E1 stop holding E15, close E14, and pick up E9? | 152.0-167.0 s, 6 frames |
| E | 178-186 | 4 | When does E1 stop washing hands? | 178.0-186.0 s, 4 frames |

**Frames shown (26):** 13, 15.2, 17.6, 19.8, 22, 70, 72.4, 75, 77.6, 80, 125, 127.8, 130.6, 133.4, 136.2, 139, 152, 155, 158, 161, 164, 167, 178, 180.6, 183.4, 186 s  (reported back: 26; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 13.0 | E1 E2 E3 E4 E5 E7 E8 E9 E10 E11 E16 | E2 in E3; E4 in E2; E5 in E2; E7 on E5; E8 on E2; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 holding E4 | - |
| 15.2 | E1 E2 E3 E4 E5 E7 E8 E9 E10 E11 E16 | E2 in E3; E4 in E2; E5 in E2; E8 on E2; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 holding E5; E1 holding E7 | - |
| 17.6 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E16 | E2 in E3; E4 in E2; E5 in E2; E6 on E5; E8 on E2; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 holding E5; E1 holding E6 | - |
| 19.8 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E16 | E2 in E3; E4 in E2; E5 in E2; E6 on E5; E7 on E5; E8 on E2; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 touching E11; E1 touching E8 | - |
| 22.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E16 | E2 in E3; E4 in E2; E5 in E2; E6 on E5; E7 on E5; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 touching E11; E1 holding E8 | - |
| 70.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E16 | E2 in E3; E4 in E2; E5 in E2; E6 on E5; E7 on E5; E8 on E2; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 holding E4; E1 cleaning E4 | - |
| 72.4 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E14 E16 | E2 in E3; E5 in E2; E8 on E2; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 holding E4 | E6 on E5; E7 on E5 |
| 75.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E5 in E2; E6 on E5; E7 on E5; E8 on E2; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 touching E5; E1 holding E6 | - |
| 77.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E5 in E2; E7 on E5; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 holding E6; E1 holding E8; E1 cleaning E6 | - |
| 80.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E5 in E2; E7 on E5; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 holding E6; E1 holding E8; E1 cleaning E7 | - |
| 125.0 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E6 in E10; E8 on E2; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 holding E5; E1 cleaning E5 | - |
| 127.8 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E15 E16 | E2 in E3; E4 in E10; E5 in E2; E6 in E10; E8 on E2; E9 on E3; E10 on E3; E15 in E2; E16 in E10; E11 on E2 | E1 holding E5; E1 touching E15 | - |
| 130.6 | E1 E2 E3 E4 E5 E6 E9 E10 E11 E16 | E2 in E3; E4 in E10; E5 in E10; E6 in E10; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 holding E5; E1 touching E4 | - |
| 133.4 | E1 E2 E3 E4 E8 E9 E10 E11 E13 E14 E15 E16 | E2 in E3; E4 in E10; E8 on E2; E9 on E3; E10 on E3; E14 on E13; E15 in E2; E16 in E10; E11 on E2 | E1 opening E14; E1 touching E15 | - |
| 136.2 | E1 E2 E3 E4 E5 E8 E9 E10 E11 E15 E16 | E2 in E3; E4 in E10; E5 in E10; E8 on E2; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 holding E15 | - |
| 139.0 | E1 E2 E3 E8 E9 E10 E11 E13 E14 E15 | E2 in E3; E8 on E2; E9 on E3; E10 on E3; E14 on E13; E11 on E2 | E1 holding E15; E1 touching E14 | - |
| 152.0 | E1 E2 E3 E13 E14 E15 | E2 in E3; E14 on E13 | E1 holding E15 | - |
| 155.0 | E1 E2 E3 E4 E8 E9 E10 E11 E15 E16 | E2 in E3; E4 in E10; E8 on E2; E9 on E3; E10 on E3; E15 in E2; E16 in E10; E11 on E2 | E1 touching E15 | - |
| 158.0 | E1 E2 E3 E10 E13 E14 | E2 in E3; E10 on E3; E14 on E13 | E1 closing E14 | - |
| 161.0 | E1 E2 E3 E13 E14 | E2 in E3; E14 on E13 | E1 closing E14 | - |
| 164.0 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E5 in E10; E6 in E10; E8 on E2; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 touching E9 | - |
| 167.0 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E5 in E10; E6 in E10; E8 on E2; E10 on E3; E16 in E10; E11 on E2 | E1 holding E9 | - |
| 178.0 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E5 in E10; E6 in E10; E8 on E2; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 cleaning E1 | - |
| 180.6 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E5 in E10; E6 in E10; E8 on E2; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | E1 cleaning E1 | - |
| 183.4 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E5 in E10; E6 in E10; E8 on E2; E9 on E3; E10 on E3; E16 in E10; E11 on E2 | - | - |
| 186.0 | E1 E3 E13 E14 E17 E18 E19 | E14 on E13; E18 on E17; E19 hanging from E17 | E1 touching E19 | - |

**Accepted without looking again:** R2: Static state E12 next to E14.; R4: Static state E12 on E13.

**Next move:** look: Check remaining strong peaks at 83, 97, 191, 194, and 201 s.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E2 (sink) in E3 (countertop) | state | 0, 13, 13.8, 15.2, 17.6, 19.8, 22, 27.8, 41.6, 55.4, 69.2, 70, 72.4, 75, 77.6, 80, 83.2, 97, 110.8, 124.6, 125, 127.8, 130.6, 133.4, 136.2, 138.6, 139, 152, 152.4, 155, 158, 161, 164, 166.2, 167, 178, 180, 180.6, 183.4, 194, 207.8 | 0-208 (confirmed) |
| R2 | E12 (fridge) next to E14 (cabinet) | state | 0 | 0-6.5 (start/end rough) ACCEPTED: Static state E12 next to E14. |
| R3 | E14 (cabinet) on E13 (floor) | state | 0, 133.4, 139, 152, 152.4, 158, 161, 186, 207.8 | 0-208 (confirmed) |
| R4 | E12 (fridge) on E13 (floor) | state | 0 | 0-6.5 (start/end rough) ACCEPTED: Static state E12 on E13. |
| R5 | E1 (adult) holding E4 (bowl) | action | 0; 13; 27.8; 41.6; 55.4; 69.2, 70, 72.4 | 0-6.9 (seen once); 6.5-13.4 (seen once); 24.9-51.4 (seen once); 31.8-58.3 (seen once); 38.7-65.2 (seen once); 45.6-73.7 (start/end rough) |
| R6 | E4 (bowl) in E2 (sink) | state | 13, 13.8, 15.2, 17.6, 19.8, 22; 70 | 6.5-24.9 (start/end rough); 69.6-71.2 (start/end rough) |
| R7 | E5 (plate) in E2 (sink) | state | 13, 13.8, 15.2, 17.6, 19.8, 22, 27.8, 41.6, 55.4, 69.2, 70, 72.4, 75, 77.6, 80, 83.2, 97; 127.8 | 6.5-103.9 (start/end rough); 126.4-129.2 (start/end rough) |
| R8 | E6 (knife) on E5 (plate) | state | 13.8, 17.6, 19.8, 22, 27.8, 41.6, 55.4, 69.2, 70, 75 | 13.4-76.3 (start/end rough) |
| R9 | E8 (sponge) on E2 (sink) | state | 13, 13.8, 15.2, 17.6, 19.8; 55.4, 69.2, 70, 72.4, 75; 97; 124.6, 125, 127.8, 133.4, 136.2, 138.6, 139, 155, 164, 166.2, 167, 178, 180, 180.6, 183.4 | 6.5-20.9 (start/end rough); 48.5-76.3 (start/end rough); 90.1-103.9 (start/end rough); 117.7-184.7 (start/end rough) |
| R10 | E9 (bottle) on E3 (countertop) | state | 13, 13.8, 15.2, 17.6, 19.8, 22, 27.8, 41.6, 55.4, 69.2, 70, 72.4, 75, 77.6, 80, 83.2, 97, 110.8, 124.6, 125, 127.8, 130.6, 133.4, 136.2, 139, 155, 164; 178, 180, 180.6, 183.4 | 6.5-165.1 (start/end rough); 172.5-184.7 (start/end rough) |
| R11 | E10 (rack) on E3 (countertop) | state | 13, 13.8, 15.2, 17.6, 19.8, 22, 27.8, 41.6, 55.4, 69.2, 70, 72.4, 75, 77.6, 80, 83.2, 97, 110.8, 124.6, 125, 127.8, 130.6, 133.4, 136.2, 139, 155, 158, 164, 166.2, 167, 178, 180, 180.6, 183.4, 194, 207.8 | 6.5-208 (start/end rough) |
| R12 | E16 (glass) in E10 (rack) | state | 13, 13.8, 15.2, 17.6, 19.8, 22, 27.8, 41.6, 55.4, 69.2, 70, 72.4, 75, 77.6, 80, 83.2, 97, 110.8, 124.6, 125, 127.8, 130.6, 133.4, 136.2, 155, 164, 166.2, 167, 178, 180, 180.6, 183.4, 194, 207.8 | 6.5-208 (start/end rough) |
| R13 | E1 (adult) holding E6 (knife) | action | 13.8; 17.6; 75, 77.6, 80 | 13.4-16.8 (seen once); 16.4-18.7 (seen once); 73.7-88.5 (start/end rough) |
| R14 | E1 (adult) cleaning E5 (plate) | action | 13.8; 83.2; 110.8; 124.6, 125 | 13.4-14.5 (seen once); 81.6-90.1 (seen once); 103.9-119.3 (seen once); 110.8-126.4 (start/end rough) |
| R15 | E7 (fork) on E5 (plate) | state | 13; 19.8, 22, 27.8, 41.6, 70, 75, 77.6, 80, 83.2 | 6.5-14.1 (start/end rough); 17.5-124.7 (start/end rough) |
| R16 | E1 (adult) cleaning E4 (bowl) | action | 27.8; 41.6; 55.4; 69.2, 70 | 24.9-50.1 (seen once); 31.8-57 (seen once); 38.7-63.9 (seen once); 45.6-71.2 (start/end rough) |
| R17 | E1 (adult) holding E8 (sponge) | action | 22; 41.6; 77.6, 80; 83.2; 110.8 | 20.9-38.7 (seen once); 30.7-48.5 (seen once); 76.3-88.5 (start/end rough); 79.1-90.1 (seen once); 103.9-117.7 (seen once) |
| R18 | E4 (bowl) in E10 (rack) | state | 75, 77.6, 80, 83.2, 97, 110.8, 124.6, 125, 127.8, 130.6, 133.4, 136.2, 155, 164, 166.2, 167, 178, 180, 180.6, 183.4, 194, 207.8 | 73.7-208 (start/end rough) |
| R19 | E6 (knife) in E10 (rack) | state | 97, 124.6, 125, 127.8, 130.6, 164, 166.2, 167, 178, 180.6, 183.4, 194, 207.8 | 88.5-208 (start/end rough) |
| R20 | E1 (adult) touching E5 (plate) | action | 75; 97 | 73.7-76.3 (seen once); 90.1-103.9 (seen once) |
| R21 | E1 (adult) holding E5 (plate) | action | 15.2, 17.6; 110.8; 124.6, 125, 127.8, 130.6 | 14.5-18.7 (start/end rough); 103.9-123.5 (seen once); 110.8-133.4 (start/end rough) |
| R22 | E1 (adult) holding E15 (others) | action | 136.2, 138.6, 139; 152, 152.4 | 134.8-147 (start/end rough); 142.7-153.7 (start/end rough) |
| R23 | E1 (adult) opening E14 (cabinet) | action | 133.4; 152.4 | 102.9-136.2 (seen once); 152.2-155.2 (seen once) |
| R24 | E5 (plate) in E10 (rack) | state | 130.6, 136.2, 164, 166.2, 167, 178, 180, 180.6, 183.4, 194, 207.8 | 129.2-208 (start/end rough) |
| R25 | E7 (fork) in E10 (rack) | state | 166.2 | 124.7-166.6 (start/end rough) |
| R26 | E1 (adult) holding E9 (bottle) | action | 166.2, 167 | 165.1-172.5 (start/end rough) |
| R27 | E1 (adult) cleaning E1 (adult) | action | 178, 180, 180.6 | 172.5-182 (start/end rough) |
| R28 | E18 (teapot) on E17 (stove) | state | 186, 207.8 | 184.7-208 (start/end rough) |
| R29 | E19 (towel) hanging from E17 (stove) | state | 186, 207.8 | 184.7-208 (start/end rough) |
| R30 | E11 (faucet) on E2 (sink) | state | 13; 15.2, 17.6, 19.8, 22; 70, 72.4, 75, 77.6, 80; 125, 127.8, 130.6, 133.4, 136.2, 139, 155, 164; 167, 178; 180.6, 183.4 | 6.5-13.4 (start/end rough); 14.5-24.9 (start/end rough); 69.6-81.6 (start/end rough); 124.8-165.1 (start/end rough); 166.6-179 (confirmed); 180.3-184.7 (start/end rough) |
| R31 | E1 (adult) holding E7 (fork) | action | 15.2 | 14.1-17.5 (seen once) |
| R32 | E1 (adult) touching E11 (faucet) | action | 19.8, 22 | 18.7-24.9 (start/end rough) |
| R33 | E1 (adult) touching E8 (sponge) | action | 19.8 | 18.7-20.9 (seen once) |
| R34 | E1 (adult) cleaning E6 (knife) | action | 77.6 | 76.3-78.8 (seen once) |
| R35 | E1 (adult) cleaning E7 (fork) | action | 80 | 78.8-81.6 (seen once) |
| R36 | E15 (others) in E2 (sink) | state | 127.8, 133.4; 155 | 126.4-134.8 (start/end rough); 153.7-156.5 (start/end rough) |
| R37 | E1 (adult) touching E15 (others) | action | 127.8; 133.4; 155 | 126.4-132 (seen once); 132-134.8 (seen once); 153.7-156.5 (seen once) |
| R38 | E1 (adult) touching E4 (bowl) | action | 130.6 | 129.2-132 (seen once) |
| R39 | E1 (adult) touching E14 (cabinet) | action | 139 | 136.2-145.5 (seen once) |
| R40 | E1 (adult) closing E14 (cabinet) | action | 158, 161 | 155.2-173.5 (start/end rough) |
| R41 | E1 (adult) touching E9 (bottle) | action | 164 | 159.5-165.1 (seen once) |
| R42 | E1 (adult) touching E19 (towel) | action | 186 | 184.7-190 (seen once) |

**Still open:** R5 0-0 s (seen once); R5 13-13 s (seen once); R5 27.8-27.8 s (seen once); R5 41.6-41.6 s (seen once); R5 55.4-55.4 s (seen once); R5 69.2-72.4 s (start/end rough); R6 13-22 s (start/end rough); R6 70-70 s (start/end rough); R7 13-97 s (start/end rough); R7 127.8-127.8 s (start/end rough); R8 13.8-75 s (start/end rough); R9 13-19.8 s (start/end rough); R9 55.4-75 s (start/end rough); R9 97-97 s (start/end rough); R9 124.6-183.4 s (start/end rough); R10 13-164 s (start/end rough); R10 178-183.4 s (start/end rough); R11 13-207.8 s (start/end rough); R12 13-207.8 s (start/end rough); R13 13.8-13.8 s (seen once); R13 17.6-17.6 s (seen once); R13 75-80 s (start/end rough); R14 13.8-13.8 s (seen once); R14 83.2-83.2 s (seen once); R14 110.8-110.8 s (seen once); R14 124.6-125 s (start/end rough); R15 13-13 s (start/end rough); R15 19.8-83.2 s (start/end rough); R16 27.8-27.8 s (seen once); R16 41.6-41.6 s (seen once); R16 55.4-55.4 s (seen once); R16 69.2-70 s (start/end rough); R17 22-22 s (seen once); R17 41.6-41.6 s (seen once); R17 77.6-80 s (start/end rough); R17 83.2-83.2 s (seen once); R17 110.8-110.8 s (seen once); R18 75-207.8 s (start/end rough); R19 97-207.8 s (start/end rough); R20 75-75 s (seen once); R20 97-97 s (seen once); R21 15.2-17.6 s (start/end rough); R21 110.8-110.8 s (seen once); R21 124.6-130.6 s (start/end rough); R22 136.2-139 s (start/end rough); R22 152-152.4 s (start/end rough); R23 133.4-133.4 s (seen once); R23 152.4-152.4 s (seen once); R24 130.6-207.8 s (start/end rough); R25 166.2-166.2 s (start/end rough); R26 166.2-167 s (start/end rough); R27 178-180.6 s (start/end rough); R28 186-207.8 s (start/end rough); R29 186-207.8 s (start/end rough); R30 13-13 s (start/end rough); R30 15.2-22 s (start/end rough); R30 70-80 s (start/end rough); R30 125-164 s (start/end rough); R30 180.6-183.4 s (start/end rough); R31 15.2-15.2 s (seen once); R32 19.8-22 s (start/end rough); R33 19.8-19.8 s (seen once); R34 77.6-77.6 s (seen once); R35 80-80 s (seen once); R36 127.8-133.4 s (start/end rough); R36 155-155 s (start/end rough); R37 127.8-127.8 s (seen once); R37 133.4-133.4 s (seen once); R37 155-155 s (seen once); R38 130.6-130.6 s (seen once); R39 139-139 s (seen once); R40 158-161 s (start/end rough); R41 164-164 s (seen once); R42 186-186 s (seen once)

**Budget after:** 2 look(s) and 30 frame(s) left

## Look 3 (look)

**Why this look:** Check remaining strong peaks at 83, 97, 191, 194, and 201 s.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 82-88 | 4 | When does E1 finish cleaning E6/E7 and start cleaning E5? | 82.0-88.0 s, 4 frames |
| B | 95-100 | 4 | What happens at peak 97 s with E5 and E6? | 95.0-100.0 s, 4 frames |
| C | 187-196 | 5 | What happens at peaks 191 and 194 s? | 187.0-196.0 s, 5 frames |
| D | 199-207 | 5 | What happens at peaks 201 and 206 s? | 199.0-207.0 s, 5 frames |

**Frames shown (18):** 82, 84, 86, 88, 95, 96.6, 98.4, 100, 187, 189.2, 191.6, 193.8, 196, 199, 201, 203, 205, 207 s  (reported back: 18; reply parsed: True)

**New entities:** E20 = towel (white paper towel on a holder); E21 = glass (clear glass cup)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 82.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E16 in E10; E10 on E3; E9 on E3; E11 on E2; E5 in E2; E7 on E5 | E1 holding E8; E1 holding E6; E1 cleaning E6 | - |
| 84.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E13 E14 E16 | E2 in E3; E4 in E10; E16 in E10; E10 on E3; E9 on E3; E11 on E2; E5 in E2; E7 on E5; E14 on E13 | E1 holding E8; E1 holding E6 | - |
| 86.0 | E1 E2 E3 E4 E5 E7 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E16 in E10; E10 on E3; E9 on E3; E11 on E2; E5 in E2 | E1 holding E8; E1 holding E7 | - |
| 88.0 | E1 E2 E3 E4 E5 E7 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E16 in E10; E10 on E3; E9 on E3; E11 on E2; E5 in E2 | E1 holding E8; E1 holding E7; E1 cleaning E7 | - |
| 95.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E6 in E10; E16 in E10; E10 on E3; E9 on E3; E11 on E2; E8 on E2; E5 in E2 | E1 holding E7 | - |
| 96.6 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E13 E14 E16 | E2 in E3; E4 in E10; E6 in E10; E16 in E10; E10 on E3; E9 on E3; E11 on E2; E8 on E2; E5 in E2; E14 on E13 | E1 touching E5 | - |
| 98.4 | E1 E2 E3 E4 E5 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E16 in E10; E10 on E3; E9 on E3; E11 on E2; E8 on E2; E5 in E2 | E1 holding E5 | - |
| 100.0 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 E16 | E2 in E3; E4 in E10; E6 in E10; E16 in E10; E10 on E3; E9 on E3; E11 on E2; E5 in E2 | E1 holding E5; E1 holding E8; E1 cleaning E5 | - |
| 187.0 | E1 E3 E17 E20 | E20 on E3 | E1 holding E20; E1 cleaning E1 | - |
| 189.2 | E1 E3 E17 E20 | E20 on E3 | E1 holding E20; E1 cleaning E1 | - |
| 191.6 | E1 E3 E13 E14 E17 E18 E19 | E18 on E17; E19 hanging from E17; E14 on E13 | - | - |
| 193.8 | E1 E3 E4 E5 E10 E14 E17 E18 | E18 on E17; E4 in E10; E5 in E10; E10 on E3 | - | - |
| 196.0 | E1 E2 E3 E4 E5 E8 E9 E10 E11 E16 E21 | E2 in E3; E4 in E10; E5 in E10; E16 in E10; E10 on E3; E9 on E3; E11 on E2; E8 on E2 | E1 holding E21; E1 touching E11 | - |
| 199.0 | E1 E2 E3 E4 E5 E8 E9 E10 E11 E16 E21 | E2 in E3; E4 in E10; E5 in E10; E16 in E10; E10 on E3; E9 on E3; E11 on E2; E8 on E2 | E1 holding E21; E1 touching E11 | - |
| 201.0 | E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E13 E14 E15 E16 E21 | E2 in E3; E4 in E10; E5 in E10; E6 in E10; E7 in E10; E16 in E10; E10 on E3; E9 on E3; E11 on E2; E8 on E2; E15 in E2; E14 on E13 | E1 holding E21; E1 drinking from E21 | - |
| 203.0 | E2 E3 E4 E5 E6 E7 E9 E10 E13 E14 E15 E16 E17 E19 E21 | E2 in E3; E4 in E10; E5 in E10; E6 in E10; E7 in E10; E16 in E10; E10 on E3; E9 on E3; E15 in E2; E14 on E13; E19 hanging from E17 | E1 holding E21; E1 drinking from E21 | - |
| 205.0 | E1 E2 E3 E4 E5 E6 E7 E9 E10 E11 E13 E14 E15 E16 E17 E19 E21 | E2 in E3; E4 in E10; E5 in E10; E6 in E10; E7 in E10; E16 in E10; E10 on E3; E9 on E3; E11 on E2; E15 in E2; E14 on E13; E19 hanging from E17 | E1 holding E21 | - |
| 207.0 | E1 E2 E3 E4 E5 E6 E10 E13 E14 E16 E17 E18 E19 | E2 in E3; E4 in E10; E5 in E10; E6 in E10; E16 in E10; E10 on E3; E14 on E13; E18 on E17; E19 hanging from E17 | - | - |

**Next move:** answer: All key peaks and actions have been observed across the video.

**Notebook after look 3:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E2 (sink) in E3 (countertop) | state | 0, 13, 13.8, 15.2, 17.6, 19.8, 22, 27.8, 41.6, 55.4, 69.2, 70, 72.4, 75, 77.6, 80, 82, 83.2, 84, 86, 88, 95, 96.6, 97, 98.4, 100, 110.8, 124.6, 125, 127.8, 130.6, 133.4, 136.2, 138.6, 139, 152, 152.4, 155, 158, 161, 164, 166.2, 167, 178, 180, 180.6, 183.4, 194, 196, 199, 201, 203, 205, 207, 207.8 | 0-208 (confirmed) |
| R2 | E12 (fridge) next to E14 (cabinet) | state | 0 | 0-6.5 (start/end rough) ACCEPTED: Static state E12 next to E14. |
| R3 | E14 (cabinet) on E13 (floor) | state | 0, 84, 96.6, 133.4, 139, 152, 152.4, 158, 161, 186, 191.6, 201, 203, 205, 207, 207.8 | 0-208 (confirmed) |
| R4 | E12 (fridge) on E13 (floor) | state | 0 | 0-6.5 (start/end rough) ACCEPTED: Static state E12 on E13. |
| R5 | E1 (adult) holding E4 (bowl) | action | 0; 13; 27.8; 41.6; 55.4; 69.2, 70, 72.4 | 0-6.9 (seen once); 6.5-13.4 (seen once); 24.9-51.4 (seen once); 31.8-58.3 (seen once); 38.7-65.2 (seen once); 45.6-73.7 (start/end rough) |
| R6 | E4 (bowl) in E2 (sink) | state | 13, 13.8, 15.2, 17.6, 19.8, 22; 70 | 6.5-24.9 (start/end rough); 69.6-71.2 (start/end rough) |
| R7 | E5 (plate) in E2 (sink) | state | 13, 13.8, 15.2, 17.6, 19.8, 22, 27.8, 41.6, 55.4, 69.2, 70, 72.4, 75, 77.6, 80, 82, 83.2, 84, 86, 88, 95, 96.6, 97, 98.4, 100; 127.8 | 6.5-105.4 (start/end rough); 126.4-129.2 (start/end rough) |
| R8 | E6 (knife) on E5 (plate) | state | 13.8, 17.6, 19.8, 22, 27.8, 41.6, 55.4, 69.2, 70, 75 | 13.4-76.3 (start/end rough) |
| R9 | E8 (sponge) on E2 (sink) | state | 13, 13.8, 15.2, 17.6, 19.8; 55.4, 69.2, 70, 72.4, 75; 95, 96.6, 97, 98.4; 124.6, 125, 127.8, 133.4, 136.2, 138.6, 139, 155, 164, 166.2, 167, 178, 180, 180.6, 183.4, 196, 199, 201 | 6.5-20.9 (start/end rough); 48.5-76.3 (start/end rough); 91.5-99.2 (start/end rough); 117.7-202 (start/end rough) |
| R10 | E9 (bottle) on E3 (countertop) | state | 13, 13.8, 15.2, 17.6, 19.8, 22, 27.8, 41.6, 55.4, 69.2, 70, 72.4, 75, 77.6, 80, 82, 83.2, 84, 86, 88, 95, 96.6, 97, 98.4, 100, 110.8, 124.6, 125, 127.8, 130.6, 133.4, 136.2, 139, 155, 164; 178, 180, 180.6, 183.4, 196, 199, 201, 203, 205 | 6.5-165.1 (start/end rough); 172.5-206 (start/end rough) |
| R11 | E10 (rack) on E3 (countertop) | state | 13, 13.8, 15.2, 17.6, 19.8, 22, 27.8, 41.6, 55.4, 69.2, 70, 72.4, 75, 77.6, 80, 82, 83.2, 84, 86, 88, 95, 96.6, 97, 98.4, 100, 110.8, 124.6, 125, 127.8, 130.6, 133.4, 136.2, 139, 155, 158, 164, 166.2, 167, 178, 180, 180.6, 183.4, 193.8, 194, 196, 199, 201, 203, 205, 207, 207.8 | 6.5-208 (start/end rough) |
| R12 | E16 (glass) in E10 (rack) | state | 13, 13.8, 15.2, 17.6, 19.8, 22, 27.8, 41.6, 55.4, 69.2, 70, 72.4, 75, 77.6, 80, 82, 83.2, 84, 86, 88, 95, 96.6, 97, 98.4, 100, 110.8, 124.6, 125, 127.8, 130.6, 133.4, 136.2, 155, 164, 166.2, 167, 178, 180, 180.6, 183.4, 194, 196, 199, 201, 203, 205, 207, 207.8 | 6.5-208 (start/end rough) |
| R13 | E1 (adult) holding E6 (knife) | action | 13.8; 17.6; 75, 77.6, 80, 82, 84 | 13.4-16.8 (seen once); 16.4-18.7 (seen once); 73.7-89.5 (start/end rough) |
| R14 | E1 (adult) cleaning E5 (plate) | action | 13.8; 83.2; 100; 110.8; 124.6, 125 | 13.4-14.5 (seen once); 82.6-83.6 (seen once); 99.2-113.9 (seen once); 104.6-119.3 (seen once); 111.5-126.4 (start/end rough) |
| R15 | E7 (fork) on E5 (plate) | state | 13; 19.8, 22, 27.8, 41.6, 70, 75, 77.6, 80, 82, 83.2, 84 | 6.5-14.1 (start/end rough); 17.5-85 (start/end rough) |
| R16 | E1 (adult) cleaning E4 (bowl) | action | 27.8; 41.6; 55.4; 69.2, 70 | 24.9-50.1 (seen once); 31.8-57 (seen once); 38.7-63.9 (seen once); 45.6-71.2 (start/end rough) |
| R17 | E1 (adult) holding E8 (sponge) | action | 22; 41.6; 77.6, 80, 82, 83.2, 84, 86, 88; 100; 110.8 | 20.9-38.7 (seen once); 30.7-48.5 (seen once); 76.3-91.5 (start/end rough); 99.2-112.3 (seen once); 104.6-117.7 (seen once) |
| R18 | E4 (bowl) in E10 (rack) | state | 75, 77.6, 80, 82, 83.2, 84, 86, 88, 95, 96.6, 97, 98.4, 100, 110.8, 124.6, 125, 127.8, 130.6, 133.4, 136.2, 155, 164, 166.2, 167, 178, 180, 180.6, 183.4, 193.8, 194, 196, 199, 201, 203, 205, 207, 207.8 | 73.7-208 (start/end rough) |
| R19 | E6 (knife) in E10 (rack) | state | 95, 96.6, 97, 100, 124.6, 125, 127.8, 130.6, 164, 166.2, 167, 178, 180.6, 183.4, 194, 201, 203, 205, 207, 207.8 | 89.5-208 (start/end rough) |
| R20 | E1 (adult) touching E5 (plate) | action | 75; 96.6, 97 | 73.7-76.3 (seen once); 95.8-97.7 (confirmed) |
| R21 | E1 (adult) holding E5 (plate) | action | 15.2, 17.6; 98.4, 100; 110.8; 124.6, 125, 127.8, 130.6 | 14.5-18.7 (start/end rough); 97.7-118.1 (start/end rough); 103.9-123.5 (seen once); 110.8-133.4 (start/end rough) |
| R22 | E1 (adult) holding E15 (others) | action | 136.2, 138.6, 139; 152, 152.4 | 134.8-147 (start/end rough); 142.7-153.7 (start/end rough) |
| R23 | E1 (adult) opening E14 (cabinet) | action | 133.4; 152.4 | 115-136.2 (seen once); 152.2-155.2 (seen once) |
| R24 | E5 (plate) in E10 (rack) | state | 130.6, 136.2, 164, 166.2, 167, 178, 180, 180.6, 183.4, 193.8, 194, 196, 199, 201, 203, 205, 207, 207.8 | 129.2-208 (start/end rough) |
| R25 | E7 (fork) in E10 (rack) | state | 166.2, 201, 203, 205 | 130.6-206 (start/end rough) |
| R26 | E1 (adult) holding E9 (bottle) | action | 166.2, 167 | 165.1-172.5 (start/end rough) |
| R27 | E1 (adult) cleaning E1 (adult) | action | 178, 180, 180.6; 187, 189.2 | 172.5-182 (start/end rough); 186.5-190.4 (start/end rough) |
| R28 | E18 (teapot) on E17 (stove) | state | 186, 191.6, 193.8, 207, 207.8 | 184.7-208 (start/end rough) |
| R29 | E19 (towel) hanging from E17 (stove) | state | 186, 191.6, 203, 205, 207, 207.8 | 184.7-208 (start/end rough) |
| R30 | E11 (faucet) on E2 (sink) | state | 13; 15.2, 17.6, 19.8, 22; 70, 72.4, 75, 77.6, 80, 82; 84, 86, 88, 95, 96.6; 98.4, 100; 125, 127.8, 130.6, 133.4, 136.2, 139, 155, 164; 167, 178; 180.6, 183.4, 196, 199, 201, 205 | 6.5-13.4 (start/end rough); 14.5-24.9 (start/end rough); 69.6-82.6 (confirmed); 83.6-96.8 (confirmed); 97.7-105.4 (start/end rough); 124.8-165.1 (start/end rough); 166.6-179 (confirmed); 180.3-206 (confirmed) |
| R31 | E1 (adult) holding E7 (fork) | action | 15.2; 86, 88; 95 | 14.1-17.5 (seen once); 85-127.1 (start/end rough); 89.5-130.6 (seen once) |
| R32 | E1 (adult) touching E11 (faucet) | action | 19.8, 22; 196, 199 | 18.7-24.9 (start/end rough); 189.7-200 (start/end rough) |
| R33 | E1 (adult) touching E8 (sponge) | action | 19.8 | 18.7-20.9 (seen once) |
| R34 | E1 (adult) cleaning E6 (knife) | action | 77.6; 82 | 76.3-78.8 (seen once); 81-83 (seen once) |
| R35 | E1 (adult) cleaning E7 (fork) | action | 80; 88 | 78.8-81 (seen once); 87-91.5 (seen once) |
| R36 | E15 (others) in E2 (sink) | state | 127.8, 133.4; 155, 201, 203, 205 | 126.4-134.8 (start/end rough); 153.7-206 (start/end rough) |
| R37 | E1 (adult) touching E15 (others) | action | 127.8; 133.4; 155 | 126.4-132 (seen once); 132-134.8 (seen once); 153.7-178 (seen once) |
| R38 | E1 (adult) touching E4 (bowl) | action | 130.6 | 129.2-132 (seen once) |
| R39 | E1 (adult) touching E14 (cabinet) | action | 139 | 136.2-145.5 (seen once) |
| R40 | E1 (adult) closing E14 (cabinet) | action | 158, 161 | 155.2-173.5 (start/end rough) |
| R41 | E1 (adult) touching E9 (bottle) | action | 164 | 159.5-165.1 (seen once) |
| R42 | E1 (adult) touching E19 (towel) | action | 186 | 184.7-188.8 (seen once) |
| R43 | E20 (towel) on E3 (countertop) | state | 187, 189.2 | 186.5-190.4 (start/end rough) |
| R44 | E1 (adult) holding E20 (towel) | action | 187, 189.2 | 186.5-190.4 (start/end rough) |
| R45 | E1 (adult) holding E21 (glass) | action | 196, 199, 201, 203, 205 | 195-206 (confirmed) |
| R46 | E1 (adult) drinking from E21 (glass) | action | 201, 203 | 200-204 (confirmed) |

**Still open:** R5 0-0 s (seen once); R5 13-13 s (seen once); R5 27.8-27.8 s (seen once); R5 41.6-41.6 s (seen once); R5 55.4-55.4 s (seen once); R5 69.2-72.4 s (start/end rough); R6 13-22 s (start/end rough); R6 70-70 s (start/end rough); R7 13-100 s (start/end rough); R7 127.8-127.8 s (start/end rough); R8 13.8-75 s (start/end rough); R9 13-19.8 s (start/end rough); R9 55.4-75 s (start/end rough); R9 95-98.4 s (start/end rough); R9 124.6-201 s (start/end rough); R10 13-164 s (start/end rough); R10 178-205 s (start/end rough); R11 13-207.8 s (start/end rough); R12 13-207.8 s (start/end rough); R13 13.8-13.8 s (seen once); R13 17.6-17.6 s (seen once); R13 75-84 s (start/end rough); R14 13.8-13.8 s (seen once); R14 83.2-83.2 s (seen once); R14 100-100 s (seen once); R14 110.8-110.8 s (seen once); R14 124.6-125 s (start/end rough); R15 13-13 s (start/end rough); R15 19.8-84 s (start/end rough); R16 27.8-27.8 s (seen once); R16 41.6-41.6 s (seen once); R16 55.4-55.4 s (seen once); R16 69.2-70 s (start/end rough); R17 22-22 s (seen once); R17 41.6-41.6 s (seen once); R17 77.6-88 s (start/end rough); R17 100-100 s (seen once); R17 110.8-110.8 s (seen once); R18 75-207.8 s (start/end rough); R19 95-207.8 s (start/end rough); R20 75-75 s (seen once); R21 15.2-17.6 s (start/end rough); R21 98.4-100 s (start/end rough); R21 110.8-110.8 s (seen once); R21 124.6-130.6 s (start/end rough); R22 136.2-139 s (start/end rough); R22 152-152.4 s (start/end rough); R23 133.4-133.4 s (seen once); R23 152.4-152.4 s (seen once); R24 130.6-207.8 s (start/end rough); R25 166.2-205 s (start/end rough); R26 166.2-167 s (start/end rough); R27 178-180.6 s (start/end rough); R27 187-189.2 s (start/end rough); R28 186-207.8 s (start/end rough); R29 186-207.8 s (start/end rough); R30 13-13 s (start/end rough); R30 15.2-22 s (start/end rough); R30 98.4-100 s (start/end rough); R30 125-164 s (start/end rough); R31 15.2-15.2 s (seen once); R31 86-88 s (start/end rough); R31 95-95 s (seen once); R32 19.8-22 s (start/end rough); R32 196-199 s (start/end rough); R33 19.8-19.8 s (seen once); R34 77.6-77.6 s (seen once); R34 82-82 s (seen once); R35 80-80 s (seen once); R35 88-88 s (seen once); R36 127.8-133.4 s (start/end rough); R36 155-205 s (start/end rough); R37 127.8-127.8 s (seen once); R37 133.4-133.4 s (seen once); R37 155-155 s (seen once); R38 130.6-130.6 s (seen once); R39 139-139 s (seen once); R40 158-161 s (start/end rough); R41 164-164 s (seen once); R42 186-186 s (seen once); R43 187-189.2 s (start/end rough); R44 187-189.2 s (start/end rough)

**Budget after:** 1 look(s) and 12 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| sink **in** countertop | 0-208 |
| fridge **next to** cabinet | 0-6.5 |
| cabinet **on** floor | 0-208 |
| fridge **on** floor | 0-6.5 |
| adult **holding** bowl | 0-13.4, 24.9-73.7 |
| bowl **in** sink | 6.5-24.9, 69.6-71.2 |
| plate **in** sink | 6.5-105.4, 126.4-129.2 |
| knife **on** plate | 13.4-76.3 |
| sponge **on** sink | 6.5-20.9, 48.5-76.3, 91.5-99.2, 117.7-202 |
| bottle **on** countertop | 6.5-165.1, 172.5-206 |
| rack **on** countertop | 6.5-208 |
| glass **in** rack | 6.5-208 |
| adult **holding** knife | 13.4-18.7, 73.7-89.5 |
| adult **cleaning** plate | 13.4-14.5, 82.6-83.6, 99.2-126.4 |
| fork **on** plate | 6.5-14.1, 17.5-85 |
| adult **cleaning** bowl | 24.9-71.2 |
| adult **holding** sponge | 20.9-48.5, 76.3-91.5, 99.2-117.7 |
| bowl **in** rack | 73.7-208 |
| knife **in** rack | 89.5-208 |
| adult **touching** plate | 73.7-76.3, 95.8-97.7 |
| adult **holding** plate | 14.5-18.7, 97.7-133.4 |
| adult **holding** others | 134.8-153.7 |
| adult **opening** cabinet | 115-136.2, 152.2-155.2 |
| plate **in** rack | 129.2-208 |
| fork **in** rack | 130.6-206 |
| adult **holding** bottle | 165.1-172.5 |
| adult **cleaning** adult | 172.5-182, 186.5-190.4 |
| teapot **on** stove | 184.7-208 |
| towel **hanging from** stove | 184.7-208 |
| faucet **on** sink | 6.5-24.9, 69.6-105.4, 124.8-206 |
| adult **holding** fork | 14.1-17.5, 85-130.6 |
| adult **touching** faucet | 18.7-24.9, 189.7-200 |
| adult **touching** sponge | 18.7-20.9 |
| adult **cleaning** knife | 76.3-78.8, 81-83 |
| adult **cleaning** fork | 78.8-81, 87-91.5 |
| others **in** sink | 126.4-134.8, 153.7-206 |
| adult **touching** others | 126.4-134.8, 153.7-178 |
| adult **touching** bowl | 129.2-132 |
| adult **touching** cabinet | 136.2-145.5 |
| adult **closing** cabinet | 155.2-173.5 |
| adult **touching** bottle | 159.5-165.1 |
| adult **touching** towel | 184.7-188.8 |
| towel **on** countertop | 186.5-190.4 |
| adult **holding** towel | 186.5-190.4 |
| adult **holding** glass | 195-206 |
| adult **drinking from** glass | 200-204 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| adult **holding** bowl | 0-7.8, 22.8-74.6 | adult **holding** bowl | 0-13.4, 24.9-73.7 | same | same | same | 0.87 | yes |
| adult **holding** plate | 0-6.6, 14-18.2, 98.4-131.2 | adult **holding** plate | 14.5-18.7, 97.7-133.4 | same | same | same | 0.78 | yes |
| adult **touching** faucet | 7.2-8.6, 18.4-20.2, 45.8-46.8, 126.4-127.6, 162.2-163.4, 171.6-173, 181.6-183.4, 162.2-200 | adult **touching** faucet | 18.7-24.9, 189.7-200 | same | same | same | 0.25 | no |
| adult **cleaning** bowl | 7.6-13.8 | adult **cleaning** plate | 13.4-14.5, 82.6-83.6, 99.2-126.4 | same | same | close | 0.01 | no |
| adult **holding** fork | 14-18.6, 85.2-98.2 | adult **holding** fork | 14.1-17.5, 85-130.6 | same | same | same | 0.33 | no |
| adult **holding** knife | 14-18.2, 74.6-84.8 | adult **holding** knife | 13.4-18.7, 73.7-89.5 | same | same | same | 0.68 | yes |
| adult **holding** sponge | 20.8-44.4, 76-89.8, 99-112.8 | adult **holding** sponge | 20.9-48.5, 76.3-91.5, 99.2-117.7 | same | same | same | 0.82 | yes |
| adult **touching** bowl | 129.4-131.4 | adult **touching** bowl | 129.2-132 | same | same | same | 0.71 | yes |
| adult **opening** cabinet | 133-134.2, 157.8-159 | adult **opening** cabinet | 115-136.2, 152.2-155.2 | same | same | same | 0.05 | no |
| adult **holding** others | 134.4-154.6 | adult **holding** others | 134.8-153.7 | same | same | same | 0.94 | yes |
| adult **holding** dustbin | 138.8-152 | adult **holding** others | 134.8-153.7 | same | same | different | 0.70 | no |
| adult **closing** cabinet | 152.4-153.6, 160.6-162 | adult **closing** cabinet | 155.2-173.5 | same | same | same | 0.07 | no |
| adult **touching** sink | 154.8-157.4 | adult **touching** faucet | 18.7-24.9, 189.7-200 | same | same | close | 0.00 | no |
| adult **holding** bottle | 164.2-167.4 | adult **holding** bottle | 165.1-172.5 | same | same | same | 0.28 | no |
| adult **touching** towel | 186.8-191.8 | adult **holding** towel | 186.5-190.4 | same | close | same | 0.68 | yes |
| adult **holding** glass | 194.2-206.8 | adult **holding** glass | 195-206 | same | same | same | 0.87 | yes |

**Right: 8 of 16.** Written but matching no human relation (38): sink in countertop (0-208); fridge next to cabinet (0-6.5); cabinet on floor (0-208); fridge on floor (0-6.5); bowl in sink (6.5-24.9, 69.6-71.2); plate in sink (6.5-105.4, 126.4-129.2); knife on plate (13.4-76.3); sponge on sink (6.5-20.9, 48.5-76.3, 91.5-99.2, 117.7-202); bottle on countertop (6.5-165.1, 172.5-206); rack on countertop (6.5-208); glass in rack (6.5-208); adult cleaning plate (13.4-14.5, 82.6-83.6, 99.2-126.4); fork on plate (6.5-14.1, 17.5-85); adult cleaning bowl (24.9-71.2); bowl in rack (73.7-208); knife in rack (89.5-208); adult touching plate (73.7-76.3, 95.8-97.7); adult opening cabinet (115-136.2, 152.2-155.2); plate in rack (129.2-208); fork in rack (130.6-206); adult holding bottle (165.1-172.5); adult cleaning adult (172.5-182, 186.5-190.4); teapot on stove (184.7-208); towel hanging from stove (184.7-208); faucet on sink (6.5-24.9, 69.6-105.4, 124.8-206); adult holding fork (14.1-17.5, 85-130.6); adult touching faucet (18.7-24.9, 189.7-200); adult touching sponge (18.7-20.9); adult cleaning knife (76.3-78.8, 81-83); adult cleaning fork (78.8-81, 87-91.5); others in sink (126.4-134.8, 153.7-206); adult touching others (126.4-134.8, 153.7-178); adult touching cabinet (136.2-145.5); adult closing cabinet (155.2-173.5); adult touching bottle (159.5-165.1); adult touching towel (184.7-188.8); towel on countertop (186.5-190.4); adult drinking from glass (200-204)
