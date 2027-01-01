# Video P11_23 (epic_kitchen, 62.8 s): every step of version 7

**Looks used:** 2 of 4  |  **frames:** 31 of 41  |  **model calls:** 2  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 22.2%, precision 7.4%; exact words: recall 22.2%  |  **version 5 on this video:** lenient recall 0.0%, precision 0.0%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 3 24 27 30 52 60
- weak peaks (s): 9 12 22 33 35 43
- quiet stretches: none
- scene cuts (s): none

## Step 2. The code prepares the start

- backbone frames (s): 0, 7.83, 15.65, 23.48, 31.3, 39.12, 46.95, 54.77, 62.6
- budget: 4 looks and 41 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (9):** 0, 7.8, 15.6, 23.4, 31.2, 39.2, 47, 54.8, 62.6 s  (reported back: 9; reply parsed: True)

**New entities:** E1 = adult (person in grey t-shirt and plaid shorts (first-person POV)); E2 = floor (beige kitchen and room floor); E3 = stove (silver electric stove on countertop); E4 = countertop (black speckled kitchen countertop); E5 = oven (silver oven under the stove); E6 = cloth (blue oven cloth hanging on oven handle); E7 = fridge (small white under-counter fridge); E8 = dustbin (round trash bin on floor); E9 = cabinet (white kitchen wall cabinet above sink); E10 = bowl (white ceramic bowl); E11 = sink (metal kitchen sink); E12 = spoon (silver metal spoon); E13 = bottle (plastic milk bottle with blue cap); E14 = beverage (white milk in bowl); E15 = chair (blue rolling office chair); E16 = table (white desk table); E17 = box (purple cereal box); E18 = grain (brown cereal flakes); E19 = pot (cooking pot with glass lid on stove); E20 = paper (green and white leaflet on table)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 E5 E6 E7 E8 | E1 standing on E2; E3 on E4; E6 hanging from E5; E8 on E2 | - | - |
| 7.8 | E1 E9 E10 E11 | E10 in E9 | E1 touching E10 | - |
| 15.6 | E1 E2 E3 E4 E10 E12 E13 | E1 standing on E2; E3 on E4; E10 on E4; E12 in E10 | E1 holding E13 | - |
| 23.4 | E1 E2 E3 E4 E7 E10 E12 E13 E14 | E1 standing on E2; E3 on E4; E10 on E4; E12 in E10; E14 in E10 | E1 holding E13; E1 closing E7 | - |
| 31.2 | E1 E2 E7 E8 E15 E16 | E1 standing on E2; E8 on E2; E15 on E2; E16 on E2 | - | - |
| 39.2 | E1 E2 E17 | - | E1 grabbing E17 | - |
| 47.0 | E1 E2 E3 E4 E5 E6 E17 E19 | E1 standing on E2; E3 on E4; E6 hanging from E5; E19 on E3 | E1 holding E17; E1 opening E17 | - |
| 54.8 | E1 E2 E3 E4 E8 E10 E14 E17 E18 | E1 standing on E2; E3 on E4; E8 on E2; E10 on E4; E14 in E10; E18 in E10 | E1 holding E17 | - |
| 62.6 | E1 E2 E7 E10 E12 E14 E15 E16 E17 E18 E20 | E1 sitting on E15; E10 on E16; E12 in E10; E14 in E10; E18 in E10; E17 on E2; E20 on E16 | - | - |

**Next move:** look: Check open actions: picking bowl from cabinet, holding/pouring milk and closing fridge, grabbing/opening/pouring cereal box, and sitting down at the table.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) standing on E2 (floor) | state | 0, 15.6, 23.4, 31.2; 47, 54.8 | 0-35.2 (start/end rough); 43.1-58.7 (start/end rough) |
| R2 | E3 (stove) on E4 (countertop) | state | 0, 15.6, 23.4, 47, 54.8 | 0-58.7 (start/end rough) |
| R3 | E6 (cloth) hanging from E5 (oven) | state | 0, 47 | 0-50.9 (start/end rough) |
| R4 | E8 (dustbin) on E2 (floor) | state | 0, 31.2, 54.8 | 0-58.7 (start/end rough) |
| R5 | E10 (bowl) in E9 (cabinet) | state | 7.8 | 3.9-11.7 (start/end rough) |
| R6 | E1 (adult) touching E10 (bowl) | action | 7.8 | 3.9-11.7 (seen once) |
| R7 | E10 (bowl) on E4 (countertop) | state | 15.6, 23.4, 54.8 | 11.7-58.7 (start/end rough) |
| R8 | E12 (spoon) in E10 (bowl) | state | 15.6, 23.4, 62.6 | 11.7-62.8 (start/end rough) |
| R9 | E1 (adult) holding E13 (bottle) | action | 15.6; 23.4 | 11.7-19.5 (seen once); 19.5-27.3 (seen once) |
| R10 | E14 (beverage) in E10 (bowl) | state | 23.4, 54.8, 62.6 | 19.5-62.8 (start/end rough) |
| R11 | E1 (adult) closing E7 (fridge) | action | 23.4 | 11.7-27.3 (seen once) |
| R12 | E15 (chair) on E2 (floor) | state | 31.2 | 27.3-46.9 (start/end rough) |
| R13 | E16 (table) on E2 (floor) | state | 31.2 | 27.3-46.9 (start/end rough) |
| R14 | E1 (adult) grabbing E17 (box) | action | 39.2 | 35.2-43.1 (seen once) |
| R15 | E19 (pot) on E3 (stove) | state | 47 | 43.1-50.9 (start/end rough) |
| R16 | E1 (adult) holding E17 (box) | action | 47; 54.8 | 43.1-54.8 (seen once); 47-58.7 (seen once) |
| R17 | E1 (adult) opening E17 (box) | action | 47 | 43.1-50.9 (seen once) |
| R18 | E18 (grain) in E10 (bowl) | state | 54.8, 62.6 | 50.9-62.8 (start/end rough) |
| R19 | E1 (adult) sitting on E15 (chair) | state | 62.6 | 46.9-62.8 (start/end rough) |
| R20 | E10 (bowl) on E16 (table) | state | 62.6 | 58.7-62.8 (start/end rough) |
| R21 | E17 (box) on E2 (floor) | state | 62.6 | 58.7-62.8 (start/end rough) |
| R22 | E20 (paper) on E16 (table) | state | 62.6 | 58.7-62.8 (start/end rough) |

**Still open:** R1 0-31.2 s (start/end rough); R1 47-54.8 s (start/end rough); R2 0-54.8 s (start/end rough); R3 0-47 s (start/end rough); R4 0-54.8 s (start/end rough); R5 7.8-7.8 s (start/end rough); R6 7.8-7.8 s (seen once); R7 15.6-54.8 s (start/end rough); R8 15.6-62.6 s (start/end rough); R9 15.6-15.6 s (seen once); R9 23.4-23.4 s (seen once); R10 23.4-62.6 s (start/end rough); R11 23.4-23.4 s (seen once); R12 31.2-31.2 s (start/end rough); R13 31.2-31.2 s (start/end rough); R14 39.2-39.2 s (seen once); R15 47-47 s (start/end rough); R16 47-47 s (seen once); R16 54.8-54.8 s (seen once); R17 47-47 s (seen once); R18 54.8-62.6 s (start/end rough); R19 62.6-62.6 s (start/end rough); R20 62.6-62.6 s (start/end rough); R21 62.6-62.6 s (start/end rough); R22 62.6-62.6 s (start/end rough)

**Budget after:** 3 look(s) and 32 frame(s) left

## Look 2 (look)

**Why this look:** Check open actions: picking bowl from cabinet, holding/pouring milk and closing fridge, grabbing/opening/pouring cereal box, and sitting down at the table.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 6-13 | 4 | When does E1 touch/pick E10 from E9? | 6.0-13.0 s, 4 frames |
| B | 14.5-26.5 | 5 | When does E1 hold E13, pour milk, and close E7? | 14.5-26.5 s, 5 frames |
| C | 38-49 | 5 | When does E1 grab, hold, and open E17? | 38.0-49.0 s, 5 frames |
| D | 51-58 | 4 | When does E1 pour cereal from E17 into E10? | 51.0-58.0 s, 4 frames |
| E | 58.5-62.6 | 4 | When does E1 sit on E15 and place E10 on E16? | 58.5-62.8 s, 4 frames |

**Frames shown (22):** 6, 8.4, 10.6, 13, 14.4, 17.6, 20.4, 23.6, 26.4, 38, 40.8, 43.6, 46.2, 49, 51, 53.4, 55.6, 58, 58.4, 59.8, 61.2, 62.6 s  (reported back: 22; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 6.0 | E1 E9 E11 | - | E1 opening E9 | - |
| 8.4 | E1 E9 E10 E11 | - | E1 holding E10 | - |
| 10.6 | E9 E11 | - | - | - |
| 13.0 | E1 E2 E3 E4 E7 E8 E10 E13 E16 | E1 standing on E2; E3 on E4; E7 on E2; E8 on E2; E13 on E4; E16 on E2 | E1 holding E10 | - |
| 14.4 | E1 E2 E3 E4 E6 E10 E12 E13 E19 | E1 standing on E2; E3 on E4; E19 on E3; E6 hanging from E5; E10 on E4; E12 in E10; E13 on E4 | - | - |
| 17.6 | E1 E2 E3 E4 E6 E7 E8 E10 E12 E13 E14 E19 | E1 standing on E2; E3 on E4; E19 on E3; E6 hanging from E5; E8 on E2; E10 on E4; E12 in E10; E14 in E10 | E1 holding E13 | - |
| 20.4 | E1 E2 E3 E4 E6 E7 E8 E10 E12 E13 E14 E19 | E1 standing on E2; E3 on E4; E19 on E3; E6 hanging from E5; E8 on E2; E10 on E4; E12 in E10; E14 in E10 | E1 holding E13 | - |
| 23.6 | E1 E2 E3 E4 E7 E10 E12 E13 E14 | E1 standing on E2; E3 on E4; E10 on E4; E12 in E10; E14 in E10 | E1 holding E13; E1 closing E7 | - |
| 26.4 | E1 E2 E7 E8 E15 E16 E17 | E1 standing on E2; E7 on E2; E8 on E2; E15 on E2; E16 on E2 | E1 holding E17; E1 opening E17 | - |
| 38.0 | E1 E2 | E1 standing on E2 | - | - |
| 40.8 | E1 E2 | - | - | - |
| 43.6 | E1 E2 E3 E4 E5 E6 E7 E8 E16 E17 | E1 standing on E2; E3 on E4; E6 hanging from E5; E7 on E2; E8 on E2; E16 on E2 | E1 holding E17 | - |
| 46.2 | E1 E2 E3 E4 E10 E14 E17 E19 | E1 standing on E2; E3 on E4; E19 on E3; E10 on E4; E14 in E10 | E1 holding E17; E1 opening E17 | - |
| 49.0 | E1 E2 E3 E4 E10 E14 E17 E19 | E1 standing on E2; E3 on E4; E19 on E3; E10 on E4; E14 in E10 | E1 holding E17; E1 opening E17 | - |
| 51.0 | E1 E2 E3 E4 E17 E19 | E1 standing on E2; E3 on E4; E19 on E3 | E1 holding E17; E1 opening E17 | - |
| 53.4 | E1 E2 E3 E4 E8 E10 E12 E14 E17 E18 | E1 standing on E2; E3 on E4; E8 on E2; E10 on E4; E12 in E10; E14 in E10 | E1 holding E17 | - |
| 55.6 | E1 E2 E3 E4 E8 E10 E14 E17 E18 | E1 standing on E2; E3 on E4; E8 on E2; E10 on E4; E14 in E10; E18 in E10 | E1 holding E17 | - |
| 58.0 | E1 E2 E3 E4 E6 E10 E12 E14 E17 E18 | E1 standing on E2; E3 on E4; E6 hanging from E5; E10 on E4; E12 in E10; E14 in E10; E18 in E10; E17 on E4 | E1 holding E10 | - |
| 58.4 | E1 E2 E3 E4 E6 E10 E12 E14 E17 E18 | E1 standing on E2; E3 on E4; E6 hanging from E5; E10 on E4; E12 in E10; E14 in E10; E18 in E10; E17 on E4 | E1 holding E10 | - |
| 59.8 | E1 E2 E10 E12 E14 E15 E16 E18 E20 | E1 standing on E2; E12 in E10; E14 in E10; E18 in E10; E15 on E2; E16 on E2; E20 on E16 | E1 holding E10 | - |
| 61.2 | E1 E10 E12 E14 E16 E18 E20 | E12 in E10; E14 in E10; E18 in E10; E20 on E16 | E1 holding E10 | - |
| 62.6 | E1 E2 E10 E12 E14 E15 E16 E17 E18 E20 | E1 sitting on E15; E15 on E2; E16 on E2; E10 on E16; E12 in E10; E14 in E10; E18 in E10; E17 on E2; E20 on E16 | - | - |

**Next move:** answer: All main actions and states have been bounded across the video.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) standing on E2 (floor) | state | 0, 13, 14.4, 15.6, 17.6, 20.4, 23.4, 23.6, 26.4, 31.2, 38; 43.6, 46.2, 47, 49, 51, 53.4, 54.8, 55.6, 58, 58.4, 59.8 | 0-38.6 (confirmed); 42.2-61.2 (start/end rough) |
| R2 | E3 (stove) on E4 (countertop) | state | 0, 13, 14.4, 15.6, 17.6, 20.4, 23.4, 23.6, 43.6, 46.2, 47, 49, 51, 53.4, 54.8, 55.6, 58, 58.4 | 0-59.1 (confirmed) |
| R3 | E6 (cloth) hanging from E5 (oven) | state | 0, 14.4, 17.6, 20.4, 43.6, 47, 58, 58.4 | 0-59.1 (confirmed) |
| R4 | E8 (dustbin) on E2 (floor) | state | 0, 13, 17.6, 20.4, 26.4, 31.2, 43.6, 53.4, 54.8, 55.6 | 0-56.8 (start/end rough) |
| R5 | E10 (bowl) in E9 (cabinet) | state | 7.8 | 6.9-8.1 (confirmed) |
| R6 | E1 (adult) touching E10 (bowl) | action | 7.8 | 6.9-8.1 (seen once) |
| R7 | E10 (bowl) on E4 (countertop) | state | 14.4, 15.6, 17.6, 20.4, 23.4, 23.6, 46.2, 49, 53.4, 54.8, 55.6, 58, 58.4 | 13.7-59.1 (confirmed) |
| R8 | E12 (spoon) in E10 (bowl) | state | 14.4, 15.6, 17.6, 20.4, 23.4, 23.6, 53.4, 58, 58.4, 59.8, 61.2, 62.6 | 13.7-62.8 (confirmed) |
| R9 | E1 (adult) holding E13 (bottle) | action | 15.6, 17.6, 20.4, 23.4, 23.6 | 15-25 (start/end rough) |
| R10 | E14 (beverage) in E10 (bowl) | state | 17.6, 20.4, 23.4, 23.6, 46.2, 49, 53.4, 54.8, 55.6, 58, 58.4, 59.8, 61.2, 62.6 | 16.6-62.8 (start/end rough) |
| R11 | E1 (adult) closing E7 (fridge) | action | 23.4, 23.6 | 21.9-25 (start/end rough) |
| R12 | E15 (chair) on E2 (floor) | state | 26.4, 31.2, 59.8, 62.6 | 25-62.8 (start/end rough) |
| R13 | E16 (table) on E2 (floor) | state | 13, 26.4, 31.2, 43.6, 59.8, 62.6 | 11.8-62.8 (start/end rough) |
| R14 | E1 (adult) grabbing E17 (box) | action | 39.2 | 32.8-41.4 (seen once) |
| R15 | E19 (pot) on E3 (stove) | state | 14.4, 17.6, 20.4, 46.2, 47, 49, 51 | 13.7-52.2 (start/end rough) |
| R16 | E1 (adult) holding E17 (box) | action | 26.4; 43.6, 46.2, 47, 49, 51, 53.4, 54.8, 55.6 | 25-32.8 (seen once); 41.4-56.8 (start/end rough) |
| R17 | E1 (adult) opening E17 (box) | action | 26.4; 46.2, 47, 49, 51 | 25-32.8 (seen once); 44.9-52.2 (start/end rough) |
| R18 | E18 (grain) in E10 (bowl) | state | 54.8, 55.6, 58, 58.4, 59.8, 61.2, 62.6 | 54.1-62.8 (confirmed) |
| R19 | E1 (adult) sitting on E15 (chair) | state | 62.6 | 61.2-62.8 (start/end rough) |
| R20 | E10 (bowl) on E16 (table) | state | 62.6 | 61.9-62.8 (confirmed) |
| R21 | E17 (box) on E2 (floor) | state | 62.6 | 60.5-62.8 (start/end rough) |
| R22 | E20 (paper) on E16 (table) | state | 59.8, 61.2, 62.6 | 59.1-62.8 (confirmed) |
| R23 | E1 (adult) opening E9 (cabinet) | action | 6 | 3-6.9 (seen once) |
| R24 | E1 (adult) holding E10 (bowl) | action | 8.4; 13; 58, 58.4, 59.8, 61.2 | 8.1-11.4 (seen once); 10.4-13.7 (seen once); 56.8-61.9 (start/end rough) |
| R25 | E7 (fridge) on E2 (floor) | state | 13; 26.4; 43.6 | 6.5-15.3 (start/end rough); 25-28.8 (start/end rough); 37.4-44.9 (start/end rough) |
| R26 | E13 (bottle) on E4 (countertop) | state | 13, 14.4 | 11.8-15 (start/end rough) |
| R27 | E17 (box) on E4 (countertop) | state | 58, 58.4 | 56.8-59.1 (start/end rough) |

**Still open:** R1 43.6-59.8 s (start/end rough); R4 0-55.6 s (start/end rough); R6 7.8-7.8 s (seen once); R9 15.6-23.6 s (start/end rough); R10 17.6-62.6 s (start/end rough); R11 23.4-23.6 s (start/end rough); R12 26.4-62.6 s (start/end rough); R13 13-62.6 s (start/end rough); R14 39.2-39.2 s (seen once); R15 14.4-51 s (start/end rough); R16 26.4-26.4 s (seen once); R16 43.6-55.6 s (start/end rough); R17 26.4-26.4 s (seen once); R17 46.2-51 s (start/end rough); R19 62.6-62.6 s (start/end rough); R21 62.6-62.6 s (start/end rough); R23 6-6 s (seen once); R24 8.4-8.4 s (seen once); R24 13-13 s (seen once); R24 58-61.2 s (start/end rough); R25 13-13 s (start/end rough); R25 26.4-26.4 s (start/end rough); R25 43.6-43.6 s (start/end rough); R26 13-14.4 s (start/end rough); R27 58-58.4 s (start/end rough)

**Budget after:** 2 look(s) and 10 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| adult **standing on** floor | 0-38.6, 42.2-61.2 |
| stove **on** countertop | 0-59.1 |
| cloth **hanging from** oven | 0-59.1 |
| dustbin **on** floor | 0-56.8 |
| bowl **in** cabinet | 6.9-8.1 |
| adult **touching** bowl | 6.9-8.1 |
| bowl **on** countertop | 13.7-59.1 |
| spoon **in** bowl | 13.7-62.8 |
| adult **holding** bottle | 15-25 |
| beverage **in** bowl | 16.6-62.8 |
| adult **closing** fridge | 21.9-25 |
| chair **on** floor | 25-62.8 |
| table **on** floor | 11.8-62.8 |
| adult **grabbing** box | 32.8-41.4 |
| pot **on** stove | 13.7-52.2 |
| adult **holding** box | 25-32.8, 41.4-56.8 |
| adult **opening** box | 25-32.8, 44.9-52.2 |
| grain **in** bowl | 54.1-62.8 |
| adult **sitting on** chair | 61.2-62.8 |
| bowl **on** table | 61.9-62.8 |
| box **on** floor | 60.5-62.8 |
| paper **on** table | 59.1-62.8 |
| adult **opening** cabinet | 3-6.9 |
| adult **holding** bowl | 8.1-13.7, 56.8-61.9 |
| fridge **on** floor | 6.5-15.3, 25-28.8, 37.4-44.9 |
| bottle **on** countertop | 11.8-15 |
| box **on** countertop | 56.8-59.1 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| adult **opening** fridge | 0.6-1.6, 23-23.8 | adult **opening** cabinet | 3-6.9 | same | same | close | 0.00 | no |
| adult **holding** bottle | 2.6-3.8, 14.6-24.2 | adult **holding** bottle | 15-25 | same | same | same | 0.79 | yes |
| adult **opening** cabinet | 5.6-6.4 | adult **opening** cabinet | 3-6.9 | same | same | same | 0.21 | no |
| adult **closing** cabinet | 8.6-9.4 | adult **closing** fridge | 21.9-25 | same | same | close | 0.00 | no |
| adult **holding** bowl | 12.2-14.6 | adult **holding** bowl | 8.1-13.7, 56.8-61.9 | same | same | same | 0.13 | no |
| adult **holding** spoon | 13.4-14.4 | adult **holding** bowl | 8.1-13.7, 56.8-61.9 | same | same | different | 0.03 | no |
| adult **holding** box | 25.2-27.8 | adult **holding** box | 25-32.8, 41.4-56.8 | same | same | same | 0.11 | no |
| adult **holding** box | 39-58.4 | adult **holding** box | 25-32.8, 41.4-56.8 | same | same | same | 0.57 | yes |
| adult **holding** bowl | 58.4-61.2 | adult **holding** bowl | 8.1-13.7, 56.8-61.9 | same | same | same | 0.26 | no |

**Right: 2 of 9.** Written but matching no human relation (25): adult standing on floor (0-38.6, 42.2-61.2); stove on countertop (0-59.1); cloth hanging from oven (0-59.1); dustbin on floor (0-56.8); bowl in cabinet (6.9-8.1); adult touching bowl (6.9-8.1); bowl on countertop (13.7-59.1); spoon in bowl (13.7-62.8); beverage in bowl (16.6-62.8); adult closing fridge (21.9-25); chair on floor (25-62.8); table on floor (11.8-62.8); adult grabbing box (32.8-41.4); pot on stove (13.7-52.2); adult opening box (25-32.8, 44.9-52.2); grain in bowl (54.1-62.8); adult sitting on chair (61.2-62.8); bowl on table (61.9-62.8); box on floor (60.5-62.8); paper on table (59.1-62.8); adult opening cabinet (3-6.9); adult holding bowl (8.1-13.7, 56.8-61.9); fridge on floor (6.5-15.3, 25-28.8, 37.4-44.9); bottle on countertop (11.8-15); box on countertop (56.8-59.1)
