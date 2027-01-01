# Video P04_07 (epic_kitchen, 123.0 s): every step of version 7

**Looks used:** 4 of 4  |  **frames:** 65 of 65  |  **model calls:** 4  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 19.0%, precision 12.9%; exact words: recall 9.5%  |  **version 5 on this video:** lenient recall 0.0%, precision 0.0%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 2 6 13 43 48 51 74 76 81 87 97 101 106 122
- weak peaks (s): 17 84 90
- quiet stretches: 21-35 s, 58-72 s, 108-120 s
- scene cuts (s): 14

## Step 2. The code prepares the start

- backbone frames (s): 0, 8.19, 16.37, 24.56, 32.75, 40.93, 49.12, 57.31, 65.49, 73.68, 81.87, 90.05, 98.24, 106.43, 114.61, 122.8
- budget: 4 looks and 65 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (16):** 0, 8.2, 16.4, 24.6, 32.8, 41, 49.2, 57.4, 65.4, 73.6, 81.8, 90, 98.2, 106.4, 114.6, 122.8 s  (reported back: 16; reply parsed: True)

**New entities:** E1 = adult (person wearing camera, hands and arms visible); E2 = countertop (grey granite kitchen countertop); E3 = stove (black induction cooktop built into countertop); E4 = pan (empty black frying pan on front-left of stove); E5 = pan (frying pan with vegetables and meat on back-left of stove); E6 = pan (frying pan with orange-brown food on back-right of stove); E7 = spatula (yellow-green silicone spatula); E8 = spatula (black spatula); E9 = box (clear plastic food container with blue-rimmed lid); E10 = paper (white paper towel); E11 = cabinet (grey kitchen cabinet and spice drawer); E12 = condiment (spice jars with orange and white lids); E13 = floor (dark kitchen floor); E14 = towel (green kitchen towel); E15 = oven (built-in black oven below stove); E16 = sink (stainless steel kitchen sink); E17 = microwave (silver and black microwave); E18 = pot (silver rice cooker pot); E19 = teapot (silver electric kettle); E21 = dustbin (black and silver trash bin); E22 = board (wooden cutting board with rolling pin)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E2 E3 E4 E5 E6 E7 E12 E14 E15 E16 E17 E18 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E12 on E2; E14 hanging from E15; E16 in E2; E17 on E2; E18 on E2; E19 on E2; E22 on E2 | - | - |
| 8.2 | E1 E2 E3 E4 E5 E6 E7 E11 E12 E14 E15 | E4 on E3; E6 on E3; E7 in E6; E12 on E2; E14 hanging from E15 | - | E1 opening E11 |
| 16.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E18 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E18 on E2; E19 on E2; E22 on E2 | E1 holding E9; E1 opening E9 | - |
| 24.6 | E1 E2 E3 E4 E5 E6 E7 E9 E12 E19 E22 | E4 on E3; E5 on E3; E12 on E2; E19 on E2; E22 on E2 | E1 holding E6; E1 holding E7; E1 stirring E6 | - |
| 32.8 | E1 E2 E3 E4 E5 E6 E7 E9 E12 E14 E19 E22 | E4 on E3; E5 on E3; E9 on E3; E12 on E2; E14 hanging from E15; E19 on E2; E22 on E2 | E1 holding E6; E1 holding E7 | - |
| 41.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E14 E18 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E14 hanging from E15; E18 on E2; E19 on E2; E22 on E2 | E1 holding E9 | - |
| 49.2 | E1 E2 E11 E13 E14 | - | - | E1 touching E11 |
| 57.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E14 E18 E19 E22 | E4 on E3; E6 on E3; E7 in E6; E9 on E3; E12 on E2; E14 hanging from E15; E18 on E2; E19 on E2; E22 on E2 | E1 holding E5; E1 holding E8 | - |
| 65.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E14 E19 E22 | E4 on E3; E6 on E3; E7 in E6; E9 on E3; E12 on E2; E14 hanging from E15; E19 on E2; E22 on E2 | E1 holding E5; E1 holding E8 | - |
| 73.6 | E1 E2 E3 E4 E5 E6 E7 E8 E12 E17 E18 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E17 on E2; E18 on E2; E22 on E2 | E1 touching E3 | - |
| 81.8 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E12 E14 E18 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E9 on E3; E12 on E2; E14 hanging from E15; E18 on E2; E19 on E2; E22 on E2 | E1 holding E10 | - |
| 90.0 | E2 E3 E4 E5 E6 E7 E8 E12 E18 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E18 on E2; E19 on E2; E22 on E2 | - | - |
| 98.2 | E13 E21 | E21 on E13 | - | - |
| 106.4 | E1 E11 E12 E13 E14 E16 | - | E1 holding E12 | - |
| 114.6 | E1 E11 E12 E13 | E12 in E11 | E1 touching E12 | - |
| 122.8 | E2 E3 E4 E14 E15 E16 E17 E18 E22 | E4 on E3; E14 hanging from E15; E16 in E2; E17 on E2; E18 on E2; E22 on E2 | - | - |

**Next move:** look: Refine start/end times of open actions and check strong peaks.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E4 (pan) on E3 (stove) | state | 0, 8.2, 16.4, 24.6, 32.8, 41, 57.4, 65.4, 73.6, 81.8, 90, 122.8 | 0-123 (confirmed) |
| R2 | E5 (pan) on E3 (stove) | state | 0; 16.4, 24.6, 32.8, 41; 73.6, 81.8, 90 | 0-4.1 (start/end rough); 12.3-49.2 (start/end rough); 69.5-94.1 (start/end rough) |
| R3 | E6 (pan) on E3 (stove) | state | 0, 8.2, 16.4; 41, 57.4, 65.4, 73.6, 81.8, 90 | 0-20.5 (start/end rough); 36.9-94.1 (start/end rough) |
| R4 | E7 (spatula) in E6 (pan) | state | 0, 8.2, 16.4; 41, 57.4, 65.4, 73.6, 81.8, 90 | 0-20.5 (start/end rough); 36.9-94.1 (start/end rough) |
| R5 | E12 (condiment) on E2 (countertop) | state | 0, 8.2, 16.4, 24.6, 32.8, 41, 57.4, 65.4, 73.6, 81.8, 90 | 0-94.1 (start/end rough) |
| R6 | E14 (towel) hanging from E15 (oven) | state | 0, 8.2, 32.8, 41, 57.4, 65.4, 81.8, 122.8 | 0-123 (confirmed) |
| R7 | E16 (sink) in E2 (countertop) | state | 0, 122.8 | 0-123 (confirmed) |
| R8 | E17 (microwave) on E2 (countertop) | state | 0, 73.6, 122.8 | 0-123 (confirmed) |
| R9 | E18 (pot) on E2 (countertop) | state | 0, 16.4, 41, 57.4, 73.6, 81.8, 90, 122.8 | 0-123 (confirmed) |
| R10 | E19 (teapot) on E2 (countertop) | state | 0, 16.4, 24.6, 32.8, 41, 57.4, 65.4, 81.8, 90 | 0-94.1 (start/end rough) |
| R11 | E22 (board) on E2 (countertop) | state | 0, 16.4, 24.6, 32.8, 41, 57.4, 65.4, 73.6, 81.8, 90, 122.8 | 0-123 (confirmed) |
| R12 | E1 (adult) opening E11 (cabinet) | action | - | - |
| R13 | E8 (spatula) in E5 (pan) | state | 16.4, 41; 73.6, 81.8, 90 | 12.3-49.2 (start/end rough); 69.5-94.1 (start/end rough) |
| R14 | E1 (adult) holding E9 (box) | action | 16.4; 41 | 12.3-20.5 (seen once); 36.9-49.2 (seen once) |
| R15 | E1 (adult) opening E9 (box) | action | 16.4 | 12.3-20.5 (seen once) |
| R16 | E1 (adult) holding E6 (pan) | action | 24.6; 32.8 | 20.5-32.8 (seen once); 24.6-36.9 (seen once) |
| R17 | E1 (adult) holding E7 (spatula) | action | 24.6; 32.8 | 20.5-32.8 (seen once); 24.6-36.9 (seen once) |
| R18 | E1 (adult) stirring E6 (pan) | action | 24.6 | 20.5-28.7 (seen once) |
| R19 | E9 (box) on E3 (stove) | state | 32.8; 57.4, 65.4, 81.8 | 28.7-36.9 (start/end rough); 49.2-85.9 (start/end rough) |
| R20 | E1 (adult) touching E11 (cabinet) | action | - | - |
| R21 | E1 (adult) holding E5 (pan) | action | 57.4; 65.4 | 49.2-65.5 (seen once); 53.2-69.5 (seen once) |
| R22 | E1 (adult) holding E8 (spatula) | action | 57.4; 65.4 | 49.2-65.5 (seen once); 53.2-69.5 (seen once) |
| R23 | E1 (adult) touching E3 (stove) | action | 73.6 | 69.5-77.7 (seen once) |
| R24 | E1 (adult) holding E10 (paper) | action | 81.8 | 77.7-85.9 (seen once) |
| R25 | E21 (dustbin) on E13 (floor) | state | 98.2 | 94.1-102.3 (start/end rough) |
| R26 | E1 (adult) holding E12 (condiment) | action | 106.4 | 94.1-110.5 (seen once) |
| R27 | E12 (condiment) in E11 (cabinet) | state | 114.6 | 110.5-118.7 (start/end rough) |
| R28 | E1 (adult) touching E12 (condiment) | action | 114.6 | 110.5-118.7 (seen once) |

**Still open:** R2 0-0 s (start/end rough); R2 16.4-41 s (start/end rough); R2 73.6-90 s (start/end rough); R3 0-16.4 s (start/end rough); R3 41-90 s (start/end rough); R4 0-16.4 s (start/end rough); R4 41-90 s (start/end rough); R5 0-90 s (start/end rough); R10 0-90 s (start/end rough); R13 16.4-41 s (start/end rough); R13 73.6-90 s (start/end rough); R14 16.4-16.4 s (seen once); R14 41-41 s (seen once); R15 16.4-16.4 s (seen once); R16 24.6-24.6 s (seen once); R16 32.8-32.8 s (seen once); R17 24.6-24.6 s (seen once); R17 32.8-32.8 s (seen once); R18 24.6-24.6 s (seen once); R19 32.8-32.8 s (start/end rough); R19 57.4-81.8 s (start/end rough); R21 57.4-57.4 s (seen once); R21 65.4-65.4 s (seen once); R22 57.4-57.4 s (seen once); R22 65.4-65.4 s (seen once); R23 73.6-73.6 s (seen once); R24 81.8-81.8 s (seen once); R25 98.2-98.2 s (start/end rough); R26 106.4-106.4 s (seen once); R27 114.6-114.6 s (start/end rough); R28 114.6-114.6 s (seen once)

**Budget after:** 3 look(s) and 49 frame(s) left

## Look 2 (look)

**Why this look:** Refine start/end times of open actions and check strong peaks.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 12-17 | 5 | When does E1 start holding and opening E9? | 12.0-17.0 s, 5 frames |
| B | 23-35 | 6 | When does E1 start and stop holding E6 and E7? | 23.0-35.0 s, 6 frames |
| C | 42-52 | 6 | What happens with E9, E11, E5, and E8 around 43-51s? | 42.0-52.0 s, 6 frames |
| D | 73-83 | 6 | When does E1 touch E3 and hold E10? | 73.0-83.0 s, 6 frames |
| E | 100-108 | 5 | When does E1 pick up and hold E12? | 100.0-108.0 s, 5 frames |

**Frames shown (28):** 12, 13.2, 14.4, 15.8, 17, 23, 25.4, 27.8, 30.2, 32.6, 35, 42, 44, 46, 48, 50, 52, 73, 75, 77, 79, 81, 83, 100, 102, 104, 106, 108 s  (reported back: 28; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 12.0 | E1 E9 E11 E13 E15 | E9 in E11 | E1 touching E9 | - |
| 13.2 | E1 E9 E11 E13 E14 E15 | E14 hanging from E15 | E1 holding E9 | - |
| 14.4 | E2 E3 E4 E5 E6 E7 E8 E12 E14 E15 E16 E17 E18 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E14 hanging from E15; E16 in E2; E17 on E2; E18 on E2; E19 on E2; E22 on E2 | - | - |
| 15.8 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E14 E17 E18 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E14 hanging from E15; E17 on E2; E18 on E2; E22 on E2 | E1 holding E9 | - |
| 17.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E18 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E18 on E2; E19 on E2; E22 on E2 | E1 holding E9; E1 opening E9 | - |
| 23.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E13 E14 E19 E22 | E4 on E3; E5 on E3; E8 in E5; E9 on E3; E12 on E2; E14 hanging from E15; E19 on E2; E22 on E2 | E1 holding E6; E1 holding E7 | - |
| 25.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E13 E14 E19 E22 | E4 on E3; E5 on E3; E8 in E5; E9 on E3; E12 on E2; E14 hanging from E15; E19 on E2; E22 on E2 | E1 holding E6; E1 holding E7 | - |
| 27.8 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E13 E14 E19 E22 | E4 on E3; E5 on E3; E8 in E5; E9 on E3; E12 on E2; E14 hanging from E15; E19 on E2; E22 on E2 | E1 holding E6; E1 holding E7 | - |
| 30.2 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E13 E14 E19 E22 | E4 on E3; E5 on E3; E8 in E5; E9 on E3; E12 on E2; E14 hanging from E15; E19 on E2; E22 on E2 | E1 holding E6; E1 holding E7 | - |
| 32.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E13 E14 E19 E22 | E4 on E3; E5 on E3; E8 in E5; E9 on E3; E12 on E2; E14 hanging from E15; E19 on E2; E22 on E2 | E1 holding E6; E1 holding E7 | - |
| 35.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E13 E14 E19 E22 | E4 on E3; E5 on E3; E8 in E5; E9 on E3; E12 on E2; E14 hanging from E15; E19 on E2; E22 on E2 | E1 holding E6; E1 holding E7 | - |
| 42.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E14 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E14 hanging from E15; E19 on E2; E22 on E2 | E1 holding E9 | - |
| 44.0 | E1 E2 E3 E6 E7 E9 E12 | E6 on E3; E7 in E6; E12 on E2 | E1 holding E9 | - |
| 46.0 | E1 E9 | - | E1 holding E9 | - |
| 48.0 | E1 E2 E3 E4 E5 E6 E7 E8 E12 E14 E16 E18 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E14 hanging from E15; E16 in E2; E18 on E2; E19 on E2; E22 on E2 | - | - |
| 50.0 | E2 E3 E4 E5 E6 E7 E8 E12 E14 E19 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E14 hanging from E15; E19 on E2 | - | - |
| 52.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E19 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E19 on E2 | E1 holding E9 | - |
| 73.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E13 E14 E17 E18 E19 E22 | E4 on E3; E6 on E3; E7 in E6; E9 on E3; E12 on E2; E14 hanging from E15; E17 on E2; E18 on E2; E19 on E2; E22 on E2 | E1 holding E5; E1 holding E8 | - |
| 75.0 | E1 E2 E3 E4 E5 E6 E7 E8 E12 E17 E18 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E17 on E2; E18 on E2; E22 on E2 | E1 holding E5 | - |
| 77.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E9 on E3; E12 on E2; E19 on E2; E22 on E2 | - | - |
| 79.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E13 E14 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E9 on E3; E12 on E2; E14 hanging from E15; E19 on E2; E22 on E2 | E1 touching E9 | - |
| 81.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E12 E19 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E9 on E3; E12 on E2; E19 on E2 | E1 holding E10 | - |
| 83.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E12 E14 E18 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E9 on E3; E12 on E2; E14 hanging from E15; E18 on E2; E19 on E2; E22 on E2 | E1 holding E10 | - |
| 100.0 | E1 E14 E15 | E14 hanging from E15 | - | - |
| 102.0 | E1 E2 E3 E4 E5 E6 E7 E8 E12 E14 E19 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E14 hanging from E15; E19 on E2 | E1 touching E12 | - |
| 104.0 | E1 E2 E3 E4 E5 E6 E7 E8 E12 E14 E19 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E14 hanging from E15; E19 on E2 | E1 holding E12 | - |
| 106.0 | E2 E3 E4 E5 E14 E15 E22 | E4 on E3; E14 hanging from E15; E22 on E2 | - | - |
| 108.0 | E1 E11 E12 E13 | E12 in E11 | E1 holding E11 | - |

**Accepted without looking again:** R18: brief stirring action; R23: brief touch on stove

**Next move:** look: Check open actions R21 and R22 (holding E5 and E8) around 56-68s, and strong peaks at 87s and 97s.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E4 (pan) on E3 (stove) | state | 0, 8.2, 14.4, 15.8, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 50, 52, 57.4, 65.4, 73, 73.6, 75, 77, 79, 81, 81.8, 83, 90, 102, 104, 106, 122.8 | 0-123 (confirmed) |
| R2 | E5 (pan) on E3 (stove) | state | 0; 14.4, 15.8, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 50, 52; 73.6, 75, 77, 79, 81, 81.8, 83, 90, 102, 104 | 0-4.1 (start/end rough); 11.3-54.7 (start/end rough); 73.3-105 (confirmed) |
| R3 | E6 (pan) on E3 (stove) | state | 0, 8.2, 14.4, 15.8, 16.4, 17; 41, 42, 44, 48, 50, 52, 57.4, 65.4, 73, 73.6, 75, 77, 79, 81, 81.8, 83, 90, 102, 104 | 0-20 (start/end rough); 38-105 (start/end rough) |
| R4 | E7 (spatula) in E6 (pan) | state | 0, 8.2, 14.4, 15.8, 16.4, 17; 41, 42, 44, 48, 50, 52, 57.4, 65.4, 73, 73.6, 75, 77, 79, 81, 81.8, 83, 90, 102, 104 | 0-20 (start/end rough); 38-105 (start/end rough) |
| R5 | E12 (condiment) on E2 (countertop) | state | 0, 8.2, 14.4, 15.8, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 44, 48, 50, 52, 57.4, 65.4, 73, 73.6, 75, 77, 79, 81, 81.8, 83, 90, 102 | 0-103 (confirmed) |
| R6 | E14 (towel) hanging from E15 (oven) | state | 0, 8.2, 13.2, 14.4, 15.8, 23, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 50, 57.4, 65.4, 73, 79, 81.8, 83, 100, 102, 104, 106, 122.8 | 0-123 (confirmed) |
| R7 | E16 (sink) in E2 (countertop) | state | 0, 14.4, 48, 122.8 | 0-123 (confirmed) |
| R8 | E17 (microwave) on E2 (countertop) | state | 0, 14.4, 15.8, 73, 73.6, 75, 122.8 | 0-123 (confirmed) |
| R9 | E18 (pot) on E2 (countertop) | state | 0, 14.4, 15.8, 16.4, 17, 41, 48, 57.4, 73, 73.6, 75, 81.8, 83, 90, 122.8 | 0-123 (confirmed) |
| R10 | E19 (teapot) on E2 (countertop) | state | 0, 14.4, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 50, 52, 57.4, 65.4, 73, 77, 79, 81, 81.8, 83, 90, 102, 104 | 0-105 (confirmed) |
| R11 | E22 (board) on E2 (countertop) | state | 0, 14.4, 15.8, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 57.4, 65.4, 73, 73.6, 75, 77, 79, 81.8, 83, 90, 106, 122.8 | 0-123 (confirmed) |
| R12 | E1 (adult) opening E11 (cabinet) | action | - | - |
| R13 | E8 (spatula) in E5 (pan) | state | 14.4, 15.8, 16.4, 17, 23, 25.4, 27.8, 30.2, 32.6, 35, 41, 42, 48, 50, 52; 73.6, 75, 77, 79, 81, 81.8, 83, 90, 102, 104 | 13.8-54.7 (start/end rough); 73.3-105 (confirmed) |
| R14 | E1 (adult) holding E9 (box) | action | 13.2, 15.8, 16.4, 17; 41, 42, 44, 46; 52 | 12.6-20 (start/end rough); 38-51.7 (start/end rough); 43.5-54.7 (seen once) |
| R15 | E1 (adult) opening E9 (box) | action | 16.4, 17 | 16.1-20 (start/end rough) |
| R16 | E1 (adult) holding E6 (pan) | action | 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35 | 20-38 (start/end rough) |
| R17 | E1 (adult) holding E7 (spatula) | action | 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35 | 20-38 (start/end rough) |
| R18 | E1 (adult) stirring E6 (pan) | action | 24.6 | 23.8-25 (seen once) ACCEPTED: brief stirring action |
| R19 | E9 (box) on E3 (stove) | state | 23; 25.4, 27.8, 30.2, 32.6, 32.8, 35; 57.4, 65.4, 73, 77, 79, 81, 81.8, 83 | 20-23.8 (start/end rough); 25-38 (start/end rough); 54.7-86.5 (start/end rough) |
| R20 | E1 (adult) touching E11 (cabinet) | action | - | - |
| R21 | E1 (adult) holding E5 (pan) | action | 57.4; 65.4; 73; 75 | 54.7-65.5 (seen once); 58.7-69.5 (seen once); 62.5-73.3 (seen once); 74.3-76 (seen once) |
| R22 | E1 (adult) holding E8 (spatula) | action | 57.4; 65.4; 73 | 54.7-65.5 (seen once); 58.7-69.5 (seen once); 62.5-73.3 (seen once) |
| R23 | E1 (adult) touching E3 (stove) | action | 73.6 | 73.3-74.3 (seen once) ACCEPTED: brief touch on stove |
| R24 | E1 (adult) holding E10 (paper) | action | 81, 81.8, 83 | 80-86.5 (start/end rough) |
| R25 | E21 (dustbin) on E13 (floor) | state | 98.2 | 94.1-99.1 (start/end rough) |
| R26 | E1 (adult) holding E12 (condiment) | action | 104, 106.4 | 103-107.2 (confirmed) |
| R27 | E12 (condiment) in E11 (cabinet) | state | 108, 114.6 | 107.2-118.7 (start/end rough) |
| R28 | E1 (adult) touching E12 (condiment) | action | 102; 114.6 | 92.5-103 (seen once); 111.3-118.7 (seen once) |
| R29 | E9 (box) in E11 (cabinet) | state | 12 | 10.1-12.6 (start/end rough) |
| R30 | E1 (adult) touching E9 (box) | action | 12; 79 | 10.1-12.6 (seen once); 78-80 (seen once) |
| R31 | E1 (adult) holding E11 (cabinet) | action | 108 | 107.2-111.3 (seen once) |

**Still open:** R2 0-0 s (start/end rough); R2 14.4-52 s (start/end rough); R3 0-17 s (start/end rough); R3 41-104 s (start/end rough); R4 0-17 s (start/end rough); R4 41-104 s (start/end rough); R13 14.4-52 s (start/end rough); R14 13.2-17 s (start/end rough); R14 41-46 s (start/end rough); R14 52-52 s (seen once); R15 16.4-17 s (start/end rough); R16 23-35 s (start/end rough); R17 23-35 s (start/end rough); R19 23-23 s (start/end rough); R19 25.4-35 s (start/end rough); R19 57.4-83 s (start/end rough); R21 57.4-57.4 s (seen once); R21 65.4-65.4 s (seen once); R21 73-73 s (seen once); R21 75-75 s (seen once); R22 57.4-57.4 s (seen once); R22 65.4-65.4 s (seen once); R22 73-73 s (seen once); R24 81-83 s (start/end rough); R25 98.2-98.2 s (start/end rough); R27 108-114.6 s (start/end rough); R28 102-102 s (seen once); R28 114.6-114.6 s (seen once); R29 12-12 s (start/end rough); R30 12-12 s (seen once); R30 79-79 s (seen once); R31 108-108 s (seen once)

**Budget after:** 2 look(s) and 21 frame(s) left

## Look 3 (look)

**Why this look:** Check open actions R21 and R22 (holding E5 and E8) around 56-68s, and strong peaks at 87s and 97s.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 56-68 | 6 | When does E1 start and stop holding E5 and E8? | 56.0-68.0 s, 6 frames |
| B | 85-98 | 6 | What happens around the strong peaks at 87s and 97s? | 85.0-98.0 s, 6 frames |

**Frames shown (12):** 56, 58.4, 60.8, 63.2, 65.6, 68, 85, 87.6, 90.2, 92.8, 95.4, 98 s  (reported back: 12; reply parsed: True)

**New entities:** E23 = fridge (white refrigerator)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 56.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E18 E19 E22 | E4 on E3; E6 on E3; E7 in E6; E9 on E3; E12 on E2; E18 on E2; E19 on E2; E22 on E2 | E1 holding E5; E1 holding E8 | - |
| 58.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E12 E13 E14 E18 E19 E22 | E4 on E3; E6 on E3; E7 in E6; E9 on E3; E12 on E2; E18 on E2; E19 on E2; E22 on E2 | E1 holding E5; E1 holding E8 | - |
| 60.8 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E12 E13 E14 E18 E19 E22 | E4 on E3; E6 on E3; E7 in E6; E9 on E3; E12 on E2; E18 on E2; E19 on E2; E22 on E2 | E1 holding E5; E1 holding E8 | - |
| 63.2 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E12 E13 E14 E18 E19 E22 | E4 on E3; E6 on E3; E7 in E6; E9 on E3; E12 on E2; E18 on E2; E19 on E2; E22 on E2 | E1 holding E5; E1 holding E8 | - |
| 65.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E12 E13 E14 E18 E19 E22 | E4 on E3; E6 on E3; E7 in E6; E9 on E3; E12 on E2; E18 on E2; E19 on E2; E22 on E2 | E1 holding E5; E1 holding E8 | - |
| 68.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E12 E13 E14 E18 E19 E22 | E4 on E3; E6 on E3; E7 in E6; E9 on E3; E12 on E2; E18 on E2; E19 on E2; E22 on E2 | E1 holding E5; E1 holding E8 | - |
| 85.0 | E1 E2 E3 E4 E5 E6 E7 E8 E10 E17 E18 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E17 on E2; E18 on E2; E22 on E2 | E1 holding E10 | - |
| 87.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E12 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E9 on E3; E12 on E2; E19 on E2; E22 on E2 | E1 holding E9 | - |
| 90.2 | E2 E3 E4 E5 E6 E7 E10 E12 E19 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E12 on E2; E19 on E2 | - | - |
| 92.8 | E2 E3 E6 E7 E10 E12 E23 | E6 on E3; E7 in E6; E12 on E2 | - | - |
| 95.4 | E1 E2 E3 E5 E6 E7 E9 E10 E12 E23 | E5 on E3; E6 on E3; E7 in E6; E9 in E23; E12 on E2 | E1 touching E23 | - |
| 98.0 | E1 E10 E11 E13 E21 | E21 on E13 | E1 holding E10 | - |

**Next move:** look: Check the exact start and end of E1 holding E5 and E8 using the remaining 9 frames.

**Notebook after look 3:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E4 (pan) on E3 (stove) | state | 0, 8.2, 14.4, 15.8, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 50, 52, 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68, 73, 73.6, 75, 77, 79, 81, 81.8, 83, 85, 87.6, 90, 90.2, 102, 104, 106, 122.8 | 0-123 (confirmed) |
| R2 | E5 (pan) on E3 (stove) | state | 0; 14.4, 15.8, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 50, 52; 73.6, 75, 77, 79, 81, 81.8, 83, 85, 87.6, 90, 90.2, 95.4, 102, 104 | 0-4.1 (start/end rough); 11.3-54 (start/end rough); 73.3-105 (confirmed) |
| R3 | E6 (pan) on E3 (stove) | state | 0, 8.2, 14.4, 15.8, 16.4, 17; 41, 42, 44, 48, 50, 52, 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68, 73, 73.6, 75, 77, 79, 81, 81.8, 83, 85, 87.6, 90, 90.2, 92.8, 95.4, 102, 104 | 0-20 (start/end rough); 38-105 (start/end rough) |
| R4 | E7 (spatula) in E6 (pan) | state | 0, 8.2, 14.4, 15.8, 16.4, 17; 41, 42, 44, 48, 50, 52, 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68, 73, 73.6, 75, 77, 79, 81, 81.8, 83, 85, 87.6, 90, 90.2, 92.8, 95.4, 102, 104 | 0-20 (start/end rough); 38-105 (start/end rough) |
| R5 | E12 (condiment) on E2 (countertop) | state | 0, 8.2, 14.4, 15.8, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 44, 48, 50, 52, 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68, 73, 73.6, 75, 77, 79, 81, 81.8, 83, 87.6, 90, 90.2, 92.8, 95.4, 102 | 0-103 (confirmed) |
| R6 | E14 (towel) hanging from E15 (oven) | state | 0, 8.2, 13.2, 14.4, 15.8, 23, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 50, 57.4, 65.4, 73, 79, 81.8, 83, 100, 102, 104, 106, 122.8 | 0-123 (confirmed) |
| R7 | E16 (sink) in E2 (countertop) | state | 0, 14.4, 48, 122.8 | 0-123 (confirmed) |
| R8 | E17 (microwave) on E2 (countertop) | state | 0, 14.4, 15.8, 73, 73.6, 75, 85, 122.8 | 0-123 (confirmed) |
| R9 | E18 (pot) on E2 (countertop) | state | 0, 14.4, 15.8, 16.4, 17, 41, 48, 56, 57.4, 58.4, 60.8, 63.2, 65.6, 68, 73, 73.6, 75, 81.8, 83, 85, 90, 122.8 | 0-123 (confirmed) |
| R10 | E19 (teapot) on E2 (countertop) | state | 0, 14.4, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 50, 52, 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68, 73, 77, 79, 81, 81.8, 83, 87.6, 90, 90.2, 102, 104 | 0-105 (confirmed) |
| R11 | E22 (board) on E2 (countertop) | state | 0, 14.4, 15.8, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68, 73, 73.6, 75, 77, 79, 81.8, 83, 85, 87.6, 90, 106, 122.8 | 0-123 (confirmed) |
| R12 | E1 (adult) opening E11 (cabinet) | action | - | - |
| R13 | E8 (spatula) in E5 (pan) | state | 14.4, 15.8, 16.4, 17, 23, 25.4, 27.8, 30.2, 32.6, 35, 41, 42, 48, 50, 52; 73.6, 75, 77, 79, 81, 81.8, 83, 85, 87.6, 90, 102, 104 | 13.8-54 (start/end rough); 73.3-105 (confirmed) |
| R14 | E1 (adult) holding E9 (box) | action | 13.2, 15.8, 16.4, 17; 41, 42, 44, 46; 52; 87.6 | 12.6-20 (start/end rough); 38-51 (start/end rough); 43.5-54 (seen once); 85.3-91.5 (seen once) |
| R15 | E1 (adult) opening E9 (box) | action | 16.4, 17 | 16.1-20 (start/end rough) |
| R16 | E1 (adult) holding E6 (pan) | action | 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35 | 20-38 (start/end rough) |
| R17 | E1 (adult) holding E7 (spatula) | action | 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35 | 20-38 (start/end rough) |
| R18 | E1 (adult) stirring E6 (pan) | action | 24.6 | 23.8-25 (seen once) ACCEPTED: brief stirring action |
| R19 | E9 (box) on E3 (stove) | state | 23; 25.4, 27.8, 30.2, 32.6, 32.8, 35; 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68, 73, 77, 79, 81, 81.8, 83, 87.6 | 20-23.8 (start/end rough); 25-38 (start/end rough); 54-91.5 (start/end rough) |
| R20 | E1 (adult) touching E11 (cabinet) | action | - | - |
| R21 | E1 (adult) holding E5 (pan) | action | 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68; 73; 75 | 54-70.8 (start/end rough); 62.5-73.3 (seen once); 74.3-76 (seen once) |
| R22 | E1 (adult) holding E8 (spatula) | action | 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68; 73 | 54-70.8 (start/end rough); 62.5-73.3 (seen once) |
| R23 | E1 (adult) touching E3 (stove) | action | 73.6 | 73.3-74.3 (seen once) ACCEPTED: brief touch on stove |
| R24 | E1 (adult) holding E10 (paper) | action | 81, 81.8, 83, 85; 98 | 74.5-86.3 (start/end rough); 96.7-98.1 (seen once) |
| R25 | E21 (dustbin) on E13 (floor) | state | 98, 98.2 | 96.7-99.1 (start/end rough) |
| R26 | E1 (adult) holding E12 (condiment) | action | 104, 106.4 | 103-107.2 (confirmed) |
| R27 | E12 (condiment) in E11 (cabinet) | state | 108, 114.6 | 107.2-118.7 (start/end rough) |
| R28 | E1 (adult) touching E12 (condiment) | action | 102; 114.6 | 98.7-103 (seen once); 111.3-118.7 (seen once) |
| R29 | E9 (box) in E11 (cabinet) | state | 12 | 10.1-12.6 (start/end rough) |
| R30 | E1 (adult) touching E9 (box) | action | 12; 79 | 10.1-12.6 (seen once); 78-80 (seen once) |
| R31 | E1 (adult) holding E11 (cabinet) | action | 108 | 107.2-111.3 (seen once) |
| R32 | E9 (box) in E23 (fridge) | state | 95.4 | 94.1-96.7 (start/end rough) |
| R33 | E1 (adult) touching E23 (fridge) | action | 95.4 | 94.1-96.7 (seen once) |

**Still open:** R2 0-0 s (start/end rough); R2 14.4-52 s (start/end rough); R3 0-17 s (start/end rough); R3 41-104 s (start/end rough); R4 0-17 s (start/end rough); R4 41-104 s (start/end rough); R13 14.4-52 s (start/end rough); R14 13.2-17 s (start/end rough); R14 41-46 s (start/end rough); R14 52-52 s (seen once); R14 87.6-87.6 s (seen once); R15 16.4-17 s (start/end rough); R16 23-35 s (start/end rough); R17 23-35 s (start/end rough); R19 23-23 s (start/end rough); R19 25.4-35 s (start/end rough); R19 56-87.6 s (start/end rough); R21 56-68 s (start/end rough); R21 73-73 s (seen once); R21 75-75 s (seen once); R22 56-68 s (start/end rough); R22 73-73 s (seen once); R24 81-85 s (start/end rough); R24 98-98 s (seen once); R25 98-98.2 s (start/end rough); R27 108-114.6 s (start/end rough); R28 102-102 s (seen once); R28 114.6-114.6 s (seen once); R29 12-12 s (start/end rough); R30 12-12 s (seen once); R30 79-79 s (seen once); R31 108-108 s (seen once); R32 95.4-95.4 s (start/end rough); R33 95.4-95.4 s (seen once)

**Budget after:** 1 look(s) and 9 frame(s) left

## Look 4 (look)

**Why this look:** Check the exact start and end of E1 holding E5 and E8 using the remaining 9 frames.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 48-56 | 5 | When does E1 start holding E5 and E8? | 48.0-56.0 s, 5 frames |
| B | 73-77 | 4 | When does E1 stop holding E5 and E8? | 73.0-77.0 s, 4 frames |

**Frames shown (9):** 48, 50, 52, 54, 56, 73, 74.4, 75.6, 77 s  (reported back: 9; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 48.0 | E1 E2 E3 E4 E5 E6 E7 E8 E10 E12 E13 E14 E15 E16 E18 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E14 hanging from E15; E16 in E2; E18 on E2; E19 on E2; E22 on E2 | - | - |
| 50.0 | E2 E3 E4 E5 E6 E7 E12 E14 E15 E19 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E12 on E2; E14 hanging from E15; E19 on E2 | - | E8 in E5 |
| 52.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E12 on E2; E19 on E2; E22 on E2 | E1 holding E9 | - |
| 54.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E18 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E9 on E3; E12 on E2; E18 on E2; E19 on E2; E22 on E2 | E1 holding E9 | - |
| 56.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E18 E19 E22 | E4 on E3; E6 on E3; E7 in E6; E8 in E5; E9 on E3; E12 on E2; E18 on E2; E19 on E2; E22 on E2 | E1 holding E5; E1 holding E8 | - |
| 73.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E17 E18 E19 E22 | E4 on E3; E6 on E3; E7 in E6; E8 in E5; E9 on E3; E12 on E2; E17 on E2; E18 on E2; E19 on E2; E22 on E2 | E1 holding E5; E1 holding E8 | - |
| 74.4 | E1 E2 E3 E4 E5 E6 E7 E8 E17 E18 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E17 on E2; E18 on E2; E22 on E2 | - | - |
| 75.6 | E1 E2 E3 E4 E5 E6 E7 E8 E17 E18 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E17 on E2; E18 on E2; E22 on E2 | E1 holding E5 | - |
| 77.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E12 E19 E22 | E4 on E3; E5 on E3; E6 on E3; E7 in E6; E8 in E5; E9 on E3; E12 on E2; E19 on E2; E22 on E2 | - | - |

**Next move:** answer: budget spent

**Notebook after look 4:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E4 (pan) on E3 (stove) | state | 0, 8.2, 14.4, 15.8, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 50, 52, 54, 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68, 73, 73.6, 74.4, 75, 75.6, 77, 79, 81, 81.8, 83, 85, 87.6, 90, 90.2, 102, 104, 106, 122.8 | 0-123 (confirmed) |
| R2 | E5 (pan) on E3 (stove) | state | 0; 14.4, 15.8, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 50, 52, 54; 73.6, 74.4, 75, 75.6, 77, 79, 81, 81.8, 83, 85, 87.6, 90, 90.2, 95.4, 102, 104 | 0-4.1 (start/end rough); 11.3-55 (start/end rough); 73.3-105 (confirmed) |
| R3 | E6 (pan) on E3 (stove) | state | 0, 8.2, 14.4, 15.8, 16.4, 17; 41, 42, 44, 48, 50, 52, 54, 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68, 73, 73.6, 74.4, 75, 75.6, 77, 79, 81, 81.8, 83, 85, 87.6, 90, 90.2, 92.8, 95.4, 102, 104 | 0-20 (start/end rough); 38-105 (start/end rough) |
| R4 | E7 (spatula) in E6 (pan) | state | 0, 8.2, 14.4, 15.8, 16.4, 17; 41, 42, 44, 48, 50, 52, 54, 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68, 73, 73.6, 74.4, 75, 75.6, 77, 79, 81, 81.8, 83, 85, 87.6, 90, 90.2, 92.8, 95.4, 102, 104 | 0-20 (start/end rough); 38-105 (start/end rough) |
| R5 | E12 (condiment) on E2 (countertop) | state | 0, 8.2, 14.4, 15.8, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 44, 48, 50, 52, 54, 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68, 73, 73.6, 75, 77, 79, 81, 81.8, 83, 87.6, 90, 90.2, 92.8, 95.4, 102 | 0-103 (confirmed) |
| R6 | E14 (towel) hanging from E15 (oven) | state | 0, 8.2, 13.2, 14.4, 15.8, 23, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 50, 57.4, 65.4, 73, 79, 81.8, 83, 100, 102, 104, 106, 122.8 | 0-123 (confirmed) |
| R7 | E16 (sink) in E2 (countertop) | state | 0, 14.4, 48, 122.8 | 0-123 (confirmed) |
| R8 | E17 (microwave) on E2 (countertop) | state | 0, 14.4, 15.8, 73, 73.6, 74.4, 75, 75.6, 85, 122.8 | 0-123 (confirmed) |
| R9 | E18 (pot) on E2 (countertop) | state | 0, 14.4, 15.8, 16.4, 17, 41, 48, 54, 56, 57.4, 58.4, 60.8, 63.2, 65.6, 68, 73, 73.6, 74.4, 75, 75.6, 81.8, 83, 85, 90, 122.8 | 0-123 (confirmed) |
| R10 | E19 (teapot) on E2 (countertop) | state | 0, 14.4, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 50, 52, 54, 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68, 73, 77, 79, 81, 81.8, 83, 87.6, 90, 90.2, 102, 104 | 0-105 (confirmed) |
| R11 | E22 (board) on E2 (countertop) | state | 0, 14.4, 15.8, 16.4, 17, 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35, 41, 42, 48, 52, 54, 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68, 73, 73.6, 74.4, 75, 75.6, 77, 79, 81.8, 83, 85, 87.6, 90, 106, 122.8 | 0-123 (confirmed) |
| R12 | E1 (adult) opening E11 (cabinet) | action | - | - |
| R13 | E8 (spatula) in E5 (pan) | state | 14.4, 15.8, 16.4, 17, 23, 25.4, 27.8, 30.2, 32.6, 35, 41, 42, 48, 50, 52, 54, 56; 73, 73.6, 74.4, 75, 75.6, 77, 79, 81, 81.8, 83, 85, 87.6, 90, 102, 104 | 13.8-56.7 (confirmed); 70.5-105 (start/end rough) |
| R14 | E1 (adult) holding E9 (box) | action | 13.2, 15.8, 16.4, 17; 41, 42, 44, 46; 52, 54; 87.6 | 12.6-20 (start/end rough); 38-51 (start/end rough); 43.5-55 (start/end rough); 85.3-91.5 (seen once) |
| R15 | E1 (adult) opening E9 (box) | action | 16.4, 17 | 16.1-20 (start/end rough) |
| R16 | E1 (adult) holding E6 (pan) | action | 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35 | 20-38 (start/end rough) |
| R17 | E1 (adult) holding E7 (spatula) | action | 23, 24.6, 25.4, 27.8, 30.2, 32.6, 32.8, 35 | 20-38 (start/end rough) |
| R18 | E1 (adult) stirring E6 (pan) | action | 24.6 | 23.8-25 (seen once) ACCEPTED: brief stirring action |
| R19 | E9 (box) on E3 (stove) | state | 23; 25.4, 27.8, 30.2, 32.6, 32.8, 35; 54, 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68, 73, 77, 79, 81, 81.8, 83, 87.6 | 20-23.8 (start/end rough); 25-38 (start/end rough); 53-91.5 (start/end rough) |
| R20 | E1 (adult) touching E11 (cabinet) | action | - | - |
| R21 | E1 (adult) holding E5 (pan) | action | 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68; 73; 75, 75.6 | 55-70.8 (start/end rough); 63.5-73.3 (seen once); 74.7-76.3 (confirmed) |
| R22 | E1 (adult) holding E8 (spatula) | action | 56, 57.4, 58.4, 60.8, 63.2, 65.4, 65.6, 68; 73 | 55-70.8 (start/end rough); 63.5-73.3 (seen once) |
| R23 | E1 (adult) touching E3 (stove) | action | 73.6 | 73.3-74 (seen once) ACCEPTED: brief touch on stove |
| R24 | E1 (adult) holding E10 (paper) | action | 81, 81.8, 83, 85; 98 | 74.5-86.3 (start/end rough); 96.7-98.1 (seen once) |
| R25 | E21 (dustbin) on E13 (floor) | state | 98, 98.2 | 96.7-99.1 (start/end rough) |
| R26 | E1 (adult) holding E12 (condiment) | action | 104, 106.4 | 103-107.2 (confirmed) |
| R27 | E12 (condiment) in E11 (cabinet) | state | 108, 114.6 | 107.2-118.7 (start/end rough) |
| R28 | E1 (adult) touching E12 (condiment) | action | 102; 114.6 | 98.7-103 (seen once); 111.3-118.7 (seen once) |
| R29 | E9 (box) in E11 (cabinet) | state | 12 | 10.1-12.6 (start/end rough) |
| R30 | E1 (adult) touching E9 (box) | action | 12; 79 | 10.1-12.6 (seen once); 78-80 (seen once) |
| R31 | E1 (adult) holding E11 (cabinet) | action | 108 | 107.2-111.3 (seen once) |
| R32 | E9 (box) in E23 (fridge) | state | 95.4 | 94.1-96.7 (start/end rough) |
| R33 | E1 (adult) touching E23 (fridge) | action | 95.4 | 94.1-96.7 (seen once) |

**Still open:** R2 0-0 s (start/end rough); R2 14.4-54 s (start/end rough); R3 0-17 s (start/end rough); R3 41-104 s (start/end rough); R4 0-17 s (start/end rough); R4 41-104 s (start/end rough); R13 73-104 s (start/end rough); R14 13.2-17 s (start/end rough); R14 41-46 s (start/end rough); R14 52-54 s (start/end rough); R14 87.6-87.6 s (seen once); R15 16.4-17 s (start/end rough); R16 23-35 s (start/end rough); R17 23-35 s (start/end rough); R19 23-23 s (start/end rough); R19 25.4-35 s (start/end rough); R19 54-87.6 s (start/end rough); R21 56-68 s (start/end rough); R21 73-73 s (seen once); R22 56-68 s (start/end rough); R22 73-73 s (seen once); R24 81-85 s (start/end rough); R24 98-98 s (seen once); R25 98-98.2 s (start/end rough); R27 108-114.6 s (start/end rough); R28 102-102 s (seen once); R28 114.6-114.6 s (seen once); R29 12-12 s (start/end rough); R30 12-12 s (seen once); R30 79-79 s (seen once); R31 108-108 s (seen once); R32 95.4-95.4 s (start/end rough); R33 95.4-95.4 s (seen once)

**Budget after:** 0 look(s) and 0 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| pan **on** stove | 0-123 |
| pan **on** stove | 0-4.1, 11.3-55, 73.3-105 |
| pan **on** stove | 0-20, 38-105 |
| spatula **in** pan | 0-20, 38-105 |
| condiment **on** countertop | 0-103 |
| towel **hanging from** oven | 0-123 |
| sink **in** countertop | 0-123 |
| microwave **on** countertop | 0-123 |
| pot **on** countertop | 0-123 |
| teapot **on** countertop | 0-105 |
| board **on** countertop | 0-123 |
| spatula **in** pan | 13.8-56.7, 70.5-105 |
| adult **holding** box | 12.6-20, 38-55, 85.3-91.5 |
| adult **opening** box | 16.1-20 |
| adult **holding** pan | 20-38 |
| adult **holding** spatula | 20-38 |
| adult **stirring** pan | 23.8-25 |
| box **on** stove | 20-38, 53-91.5 |
| adult **holding** pan | 55-76.3 |
| adult **holding** spatula | 55-73.3 |
| adult **touching** stove | 73.3-74 |
| adult **holding** paper | 74.5-86.3, 96.7-98.1 |
| dustbin **on** floor | 96.7-99.1 |
| adult **holding** condiment | 103-107.2 |
| condiment **in** cabinet | 107.2-118.7 |
| adult **touching** condiment | 98.7-103, 111.3-118.7 |
| box **in** cabinet | 10.1-12.6 |
| adult **touching** box | 10.1-12.6, 78-80 |
| adult **holding** cabinet | 107.2-111.3 |
| box **in** fridge | 94.1-96.7 |
| adult **touching** fridge | 94.1-96.7 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| adult **holding** cover | 1.2-3.8 | adult **holding** box | 12.6-20, 38-55, 85.3-91.5 | same | same | different | 0.00 | no |
| adult **holding** box | 4.4-7 | adult **holding** box | 12.6-20, 38-55, 85.3-91.5 | same | same | same | 0.00 | no |
| adult **opening** fridge | 5.8-6.8, 42.6-44 | adult **touching** stove | 73.3-74 | same | close | close | 0.00 | no |
| box **in** fridge | 6.8-7.8 | box **in** cabinet | 10.1-12.6 | same | same | close | 0.00 | no |
| adult **closing** fridge | 7.6-8, 47.8-48.2 | adult **touching** stove | 73.3-74 | same | close | close | 0.00 | no |
| adult **opening** cabinet | 8.2-8.8, 48.6-49.4 | adult **holding** box | 12.6-20, 38-55, 85.3-91.5 | same | close | close | 0.03 | no |
| adult **holding** box | 12.8-18.6, 40.4-47.8 | adult **holding** box | 12.6-20, 38-55, 85.3-91.5 | same | same | same | 0.43 | no |
| adult **holding** box | 50.2-94 | adult **holding** box | 12.6-20, 38-55, 85.3-91.5 | same | same | same | 0.17 | no |
| box **on** stove | 19.4-37.4 | box **on** stove | 20-38, 53-91.5 | same | same | same | 0.30 | no |
| adult **touching** spatula | 19.4-36.8 | adult **holding** spatula | 20-38, 55-73.3 | same | close | same | 0.46 | no |
| adult **holding** pan | 19-37.2 | adult **holding** pan | 20-38, 55-76.3 | same | same | same | 0.43 | no |
| vegetable **in** box | 21.6-36 | condiment **in** cabinet | 107.2-118.7 | close | same | close | 0.00 | no |
| box **in** fridge | 47.4-47.8 | box **in** cabinet | 10.1-12.6 | same | same | close | 0.00 | no |
| adult **touching** spatula | 55.2-73.4 | adult **holding** spatula | 20-38, 55-73.3 | same | close | same | 0.50 | no |
| adult **holding** pan | 54.6-77.2 | adult **holding** pan | 20-38, 55-76.3 | same | same | same | 0.52 | yes |
| adult **cleaning** stove | 83.6-87 | adult **touching** stove | 73.3-74 | same | different | same | 0.00 | no |
| adult **stepping on** dustbin | 99-100.2 | adult **touching** box | 10.1-12.6, 78-80 | same | close | close | 0.00 | no |
| adult **picking** bottle | 102.2-109.6 | adult **holding** box | 12.6-20, 38-55, 85.3-91.5 | same | close | close | 0.00 | no |
| adult **opening** drawer | 107.6-109 | adult **holding** cabinet | 107.2-111.3 | same | close | close | 0.34 | no |
| bottle **in** drawer | 109.2-121 | box **in** cabinet | 10.1-12.6 | close | same | close | 0.00 | no |
| adult **closing** drawer | 121-122.4 | adult **touching** box | 10.1-12.6, 78-80 | same | close | close | 0.00 | no |

**Right: 1 of 21.** Written but matching no human relation (25): pan on stove (0-123, 0-4.1, 11.3-55, 73.3-105, 0-20, 38-105); spatula in pan (0-20, 38-105, 13.8-56.7, 70.5-105); condiment on countertop (0-103); towel hanging from oven (0-123); sink in countertop (0-123); microwave on countertop (0-123); pot on countertop (0-123); teapot on countertop (0-105); board on countertop (0-123); adult holding box (12.6-20, 38-55, 85.3-91.5); adult opening box (16.1-20); adult holding spatula (20-38, 55-73.3); adult stirring pan (23.8-25); box on stove (20-38, 53-91.5); adult touching stove (73.3-74); adult holding paper (74.5-86.3, 96.7-98.1); dustbin on floor (96.7-99.1); adult holding condiment (103-107.2); condiment in cabinet (107.2-118.7); adult touching condiment (98.7-103, 111.3-118.7); box in cabinet (10.1-12.6); adult touching box (10.1-12.6, 78-80); adult holding cabinet (107.2-111.3); box in fridge (94.1-96.7); adult touching fridge (94.1-96.7)
