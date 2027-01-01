# Video 1011_8212773822 (vidor, 61.0 s): every step of version 7

**Looks used:** 2 of 4  |  **frames:** 25 of 40  |  **model calls:** 2  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 50.0%, precision 29.4%; exact words: recall 40.0%  |  **version 5 on this video:** lenient recall 60.0%, precision 23.1%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 33 37 39 43 56 59
- weak peaks (s): none
- quiet stretches: 2-22 s
- scene cuts (s): 55 56 57 60

## Step 2. The code prepares the start

- backbone frames (s): 0, 7.6, 15.2, 22.8, 30.4, 38, 45.6, 53.2, 60.8
- budget: 4 looks and 40 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (9):** 0, 7.6, 15.2, 22.8, 30.4, 38, 45.6, 53.2, 60.8 s  (reported back: 9; reply parsed: True)

**New entities:** E1 = adult (woman in a grey long-sleeve shirt and black pants); E2 = adult (man in a brown t-shirt and dark jeans); E3 = child (young child in a striped shirt and jeans); E4 = sofa (black leather sofa); E5 = cup (white mug held by E1); E6 = floor (light-colored carpeted floor); E7 = dog (large white dog); E8 = blanket (light blue blanket on the floor); E9 = hat (red hat on the blue blanket); E10 = tv (television in the background); E11 = cup (striped mug on the foreground table); E12 = table (black foreground table or ottoman)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 E5 E6 E8 E9 E10 | E1 sitting on E4; E3 sitting on E2; E2 on E6; E8 on E6; E9 on E8 | E1 holding E5; E2 carrying E3; E1 looking at E2 | - |
| 7.6 | E1 E2 E3 E4 E5 E6 E8 E9 E10 | E1 sitting on E4; E3 sitting on E2; E2 on E6; E8 on E6; E9 on E8 | E1 holding E5; E2 carrying E3; E1 looking at E2 | - |
| 15.2 | E1 E2 E3 E4 E5 E6 E8 E9 E10 | E1 sitting on E4; E3 sitting on E2; E2 on E6; E8 on E6; E9 on E8 | E1 holding E5; E2 carrying E3; E1 looking at E2 | - |
| 22.8 | E1 E2 E3 E4 E6 E7 E8 E9 E10 | E1 sitting on E4; E3 sitting on E2; E2 on E6; E7 on E6; E8 on E6; E9 on E8 | E2 carrying E3; E1 looking at E7 | E1 holding E5 |
| 30.4 | E1 E2 E3 E4 E5 E6 E7 E8 E10 | E1 sitting on E4; E2 on E6; E3 on E8; E7 on E6; E8 on E6 | E1 holding E5 | - |
| 38.0 | E1 E2 E4 E5 E6 E7 E11 E12 | E1 sitting on E4; E2 on E6; E11 on E12 | E1 holding E5 | - |
| 45.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E4; E3 sitting on E2; E2 on E6; E8 on E6; E9 on E8 | E1 holding E5; E2 carrying E3; E1 looking at E2 | - |
| 53.2 | E1 E2 E3 E4 E5 E6 E10 | E1 sitting on E4; E3 sitting on E2; E2 on E6 | E1 holding E5; E2 carrying E3; E2 holding E3 | - |
| 60.8 | E1 E2 E4 E6 E8 E9 E11 E12 | E1 sitting on E4; E2 on E6; E8 on E6; E9 on E8; E11 on E12 | E2 touching E9 | - |

**Next move:** look: Check when E3 gets off and back on E2's back, and inspect the strong peaks at 33-43s and 56-59s.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) sitting on E4 (sofa) | state | 0, 7.6, 15.2, 22.8, 30.4, 38, 45.6, 53.2, 60.8 | 0-61 (confirmed) |
| R2 | E3 (child) sitting on E2 (adult) | state | 0, 7.6, 15.2, 22.8; 45.6, 53.2 | 0-26.6 (start/end rough); 38-57 (start/end rough) |
| R3 | E2 (adult) on E6 (floor) | state | 0, 7.6, 15.2, 22.8, 30.4, 38, 45.6, 53.2, 60.8 | 0-61 (confirmed) |
| R4 | E8 (blanket) on E6 (floor) | state | 0, 7.6, 15.2, 22.8, 30.4, 45.6, 60.8 | 0-61 (confirmed) |
| R5 | E9 (hat) on E8 (blanket) | state | 0, 7.6, 15.2, 22.8, 45.6, 60.8 | 0-61 (confirmed) |
| R6 | E1 (adult) holding E5 (cup) | action | 0; 7.6; 15.2; 30.4; 38; 45.6; 53.2 | 0-3.8 (seen once); 3.8-11.4 (seen once); 11.4-19 (seen once); 26.6-34.2 (seen once); 34.2-41.8 (seen once); 41.8-49.4 (seen once); 49.4-57 (seen once) |
| R7 | E2 (adult) carrying E3 (child) | action | 0; 7.6; 15.2; 22.8; 45.6; 53.2 | 0-15.2 (seen once); 3.8-19 (seen once); 11.4-22.8 (seen once); 19-26.6 (seen once); 38-49.4 (seen once); 41.8-57 (seen once) |
| R8 | E1 (adult) looking at E2 (adult) | action | 0; 7.6; 15.2; 45.6 | 0-11.4 (seen once); 3.8-15.2 (seen once); 11.4-19 (seen once); 41.8-49.4 (seen once) |
| R9 | E7 (dog) on E6 (floor) | state | 22.8, 30.4 | 19-34.2 (start/end rough) |
| R10 | E1 (adult) looking at E7 (dog) | action | 22.8 | 19-26.6 (seen once) |
| R11 | E3 (child) on E8 (blanket) | state | 30.4 | 26.6-38 (start/end rough) |
| R12 | E11 (cup) on E12 (table) | state | 38, 60.8 | 34.2-61 (start/end rough) |
| R13 | E2 (adult) holding E3 (child) | action | 53.2 | 49.4-57 (seen once) |
| R14 | E2 (adult) touching E9 (hat) | action | 60.8 | 53.2-61 (seen once) |

**Still open:** R2 0-22.8 s (start/end rough); R2 45.6-53.2 s (start/end rough); R6 0-0 s (seen once); R6 7.6-7.6 s (seen once); R6 15.2-15.2 s (seen once); R6 30.4-30.4 s (seen once); R6 38-38 s (seen once); R6 45.6-45.6 s (seen once); R6 53.2-53.2 s (seen once); R7 0-0 s (seen once); R7 7.6-7.6 s (seen once); R7 15.2-15.2 s (seen once); R7 22.8-22.8 s (seen once); R7 45.6-45.6 s (seen once); R7 53.2-53.2 s (seen once); R8 0-0 s (seen once); R8 7.6-7.6 s (seen once); R8 15.2-15.2 s (seen once); R8 45.6-45.6 s (seen once); R9 22.8-30.4 s (start/end rough); R10 22.8-22.8 s (seen once); R11 30.4-30.4 s (start/end rough); R12 38-60.8 s (start/end rough); R13 53.2-53.2 s (seen once); R14 60.8-60.8 s (seen once)

**Budget after:** 3 look(s) and 31 frame(s) left

## Look 2 (look)

**Why this look:** Check when E3 gets off and back on E2's back, and inspect the strong peaks at 33-43s and 56-59s.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 24-30 | 5 | When does E3 get off E2's back? | 24.0-30.0 s, 5 frames |
| B | 38-45 | 6 | When does E3 get back on E2's back? | 38.0-45.0 s, 6 frames |
| C | 54-60.8 | 5 | What happens during the peaks at 56s and 59s? | 54.0-60.8 s, 5 frames |

**Frames shown (16):** 24, 25.6, 27, 28.4, 30, 38, 39.4, 40.8, 42.2, 43.6, 45, 54, 55.6, 57.4, 59.2, 60.8 s  (reported back: 16; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 24.0 | E1 E2 E3 E4 E6 E7 E8 E9 E10 | E1 sitting on E4; E2 on E6; E3 sitting on E2; E7 on E6; E8 on E6; E9 on E8 | E1 looking at E2; E2 carrying E3 | - |
| 25.6 | E1 E2 E3 E4 E6 E7 E8 E9 E10 | E1 sitting on E4; E2 on E6; E3 sitting on E2; E7 on E6; E8 on E6; E9 on E8 | E1 looking at E2; E2 carrying E3 | - |
| 27.0 | E1 E2 E3 E4 E6 E7 E8 E9 E10 | E1 sitting on E4; E2 on E6; E3 on E6; E7 on E6; E8 on E6; E9 on E8 | E1 looking at E2; E2 touching E3 | - |
| 28.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E4; E2 on E6; E3 on E8; E7 on E6; E8 on E6; E9 on E8 | E1 holding E5; E1 looking at E2; E2 looking at E3; E2 touching E3 | - |
| 30.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E4; E2 on E6; E3 on E8; E7 on E6; E8 on E6; E9 on E8 | E1 holding E5; E1 looking at E2; E2 looking at E3 | - |
| 38.0 | E1 E2 E4 E5 E6 E7 E11 E12 | E1 sitting on E4; E2 on E6; E7 on E6; E11 on E12 | E1 holding E5 | - |
| 39.4 | E1 E2 E3 E4 E5 E6 E8 E9 E10 | E1 sitting on E4; E2 on E6; E3 sitting on E2; E8 on E6; E9 on E8 | E1 holding E5; E1 looking at E2; E2 carrying E3 | - |
| 40.8 | E1 E2 E3 E4 E5 E6 E8 E9 E10 | E1 sitting on E4; E2 on E6; E3 sitting on E2; E8 on E6; E9 on E8 | E1 holding E5; E1 looking at E2; E2 carrying E3 | - |
| 42.2 | E1 E2 E3 E4 E5 E6 E8 E9 E10 | E1 sitting on E4; E2 on E6; E3 sitting on E2; E8 on E6; E9 on E8 | E1 holding E5; E2 carrying E3 | - |
| 43.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E4; E2 on E6; E3 sitting on E2; E7 on E6; E8 on E6; E9 on E8 | E1 holding E5; E2 carrying E3 | - |
| 45.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 sitting on E4; E2 on E6; E3 sitting on E2; E7 on E6; E8 on E6; E9 on E8 | E1 holding E5; E1 looking at E2; E2 carrying E3 | - |
| 54.0 | E1 E2 E3 E4 E5 E6 E8 E9 E10 | E1 sitting on E4; E2 on E6; E3 sitting on E2; E8 on E6; E9 on E8 | E1 holding E5; E1 looking at E2; E2 carrying E3; E2 holding E3 | - |
| 55.6 | E1 E2 E4 E5 E6 E8 E10 E11 E12 | E1 sitting on E4; E2 on E6; E8 on E6; E11 on E12 | E1 holding E5; E1 looking at E2 | - |
| 57.4 | E1 E2 E4 E5 E6 E8 E9 E10 E12 | E1 sitting on E4; E2 on E6; E8 on E6; E9 on E8 | E1 holding E5; E1 looking at E2 | - |
| 59.2 | E1 E2 E6 E8 E9 E11 E12 | E2 on E6; E8 on E6; E9 on E8; E11 on E12 | - | - |
| 60.8 | E1 E2 E6 E8 E9 E11 E12 | E2 on E6; E8 on E6; E9 on E8; E11 on E12 | E2 touching E9 | - |

**Next move:** answer: All key state transitions (E3 getting off E2 between 25.6s and 27.0s, and getting back on between 38.0s and 39.4s) and the peaks at 56s and 59s (camera motion) have been resolved.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) sitting on E4 (sofa) | state | 0, 7.6, 15.2, 22.8, 24, 25.6, 27, 28.4, 30, 30.4, 38, 39.4, 40.8, 42.2, 43.6, 45, 45.6, 53.2, 54, 55.6, 57.4, 60.8 | 0-61 (confirmed) |
| R2 | E3 (child) sitting on E2 (adult) | state | 0, 7.6, 15.2, 22.8, 24, 25.6; 39.4, 40.8, 42.2, 43.6, 45, 45.6, 53.2, 54 | 0-26.3 (confirmed); 34.9-54.8 (start/end rough) |
| R3 | E2 (adult) on E6 (floor) | state | 0, 7.6, 15.2, 22.8, 24, 25.6, 27, 28.4, 30, 30.4, 38, 39.4, 40.8, 42.2, 43.6, 45, 45.6, 53.2, 54, 55.6, 57.4, 59.2, 60.8 | 0-61 (confirmed) |
| R4 | E8 (blanket) on E6 (floor) | state | 0, 7.6, 15.2, 22.8, 24, 25.6, 27, 28.4, 30, 30.4, 39.4, 40.8, 42.2, 43.6, 45, 45.6, 54, 55.6, 57.4, 59.2, 60.8 | 0-61 (confirmed) |
| R5 | E9 (hat) on E8 (blanket) | state | 0, 7.6, 15.2, 22.8, 24, 25.6, 27, 28.4, 30, 39.4, 40.8, 42.2, 43.6, 45, 45.6, 54, 57.4, 59.2, 60.8 | 0-61 (confirmed) |
| R6 | E1 (adult) holding E5 (cup) | action | 0; 7.6; 15.2; 28.4, 30, 30.4; 38, 39.4, 40.8, 42.2, 43.6, 45, 45.6; 53.2, 54, 55.6, 57.4 | 0-3.8 (seen once); 3.8-11.4 (seen once); 11.4-19 (seen once); 27.7-34.2 (start/end rough); 34.2-49.4 (start/end rough); 49.4-58.3 (start/end rough) |
| R7 | E2 (adult) carrying E3 (child) | action | 0; 7.6; 15.2; 22.8, 24, 25.6; 39.4, 40.8, 42.2, 43.6, 45, 45.6; 53.2, 54 | 0-13.5 (seen once); 3.8-17.3 (seen once); 11.4-21.1 (seen once); 19-26.3 (start/end rough); 34.9-49.4 (start/end rough); 41.8-54.8 (start/end rough) |
| R8 | E1 (adult) looking at E2 (adult) | action | 0; 7.6; 15.2; 24, 25.6, 27, 28.4, 30; 39.4, 40.8; 45, 45.6; 54, 55.6, 57.4 | 0-11.4 (seen once); 3.8-15.2 (seen once); 11.4-19 (seen once); 23.4-30.2 (confirmed); 38.7-41.5 (confirmed); 44.3-49.4 (start/end rough); 53.6-58.3 (confirmed) |
| R9 | E7 (dog) on E6 (floor) | state | 22.8, 24, 25.6, 27, 28.4, 30, 30.4, 38, 43.6, 45 | 19-45.3 (start/end rough) |
| R10 | E1 (adult) looking at E7 (dog) | action | 22.8 | 19-23.4 (seen once) |
| R11 | E3 (child) on E8 (blanket) | state | 28.4, 30, 30.4 | 27.7-34.9 (start/end rough) |
| R12 | E11 (cup) on E12 (table) | state | 38, 55.6, 59.2, 60.8 | 34.2-61 (start/end rough) |
| R13 | E2 (adult) holding E3 (child) | action | 53.2, 54 | 49.4-54.8 (start/end rough) |
| R14 | E2 (adult) touching E9 (hat) | action | 60.8 | 60-61 (seen once) |
| R15 | E3 (child) on E6 (floor) | state | 27 | 26.3-27.7 (confirmed) |
| R16 | E2 (adult) touching E3 (child) | action | 27, 28.4 | 26.3-29.2 (confirmed) |
| R17 | E2 (adult) looking at E3 (child) | action | 28.4, 30 | 27.7-30.2 (confirmed) |

**Still open:** R2 39.4-54 s (start/end rough); R6 0-0 s (seen once); R6 7.6-7.6 s (seen once); R6 15.2-15.2 s (seen once); R6 28.4-30.4 s (start/end rough); R6 38-45.6 s (start/end rough); R6 53.2-57.4 s (start/end rough); R7 0-0 s (seen once); R7 7.6-7.6 s (seen once); R7 15.2-15.2 s (seen once); R7 22.8-25.6 s (start/end rough); R7 39.4-45.6 s (start/end rough); R7 53.2-54 s (start/end rough); R8 0-0 s (seen once); R8 7.6-7.6 s (seen once); R8 15.2-15.2 s (seen once); R8 45-45.6 s (start/end rough); R9 22.8-45 s (start/end rough); R10 22.8-22.8 s (seen once); R11 28.4-30.4 s (start/end rough); R12 38-60.8 s (start/end rough); R13 53.2-54 s (start/end rough); R14 60.8-60.8 s (seen once)

**Budget after:** 2 look(s) and 15 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| adult **sitting on** sofa | 0-61 |
| child **sitting on** adult | 0-26.3, 34.9-54.8 |
| adult **on** floor | 0-61 |
| blanket **on** floor | 0-61 |
| hat **on** blanket | 0-61 |
| adult **holding** cup | 0-19, 27.7-58.3 |
| adult **carrying** child | 0-26.3, 34.9-54.8 |
| adult **looking at** adult | 0-19, 23.4-30.2, 38.7-41.5, 44.3-49.4, 53.6-58.3 |
| dog **on** floor | 19-45.3 |
| adult **looking at** dog | 19-23.4 |
| child **on** blanket | 27.7-34.9 |
| cup **on** table | 34.2-61 |
| adult **holding** child | 49.4-54.8 |
| adult **touching** hat | 60-61 |
| child **on** floor | 26.3-27.7 |
| adult **touching** child | 26.3-29.2 |
| adult **looking at** child | 27.7-30.2 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| pillow **on** sofa | 0-61 | blanket **on** floor | 0-61 | close | same | different | 1.00 | no |
| pillow **on** others | 0-61 | blanket **on** floor | 0-61 | close | same | different | 1.00 | no |
| hat **on** others | 0-61 | hat **on** blanket | 0-61 | same | same | different | 1.00 | no |
| child **climbing** adult | 34-39 | adult **touching** child | 26.3-29.2 | close | close | close | 0.00 | no |
| adult **sitting on** sofa | 0-61 | adult **sitting on** sofa | 0-61 | same | same | same | 1.00 | yes |
| adult **on** floor | 0-61 | adult **on** floor | 0-61 | same | same | same | 1.00 | yes |
| adult **carrying** child | 0-27.2, 38.8-61 | adult **carrying** child | 0-26.3, 34.9-54.8 | same | same | same | 0.79 | yes |
| child **sitting on** adult | 0-24.6, 39-55 | child **sitting on** adult | 0-26.3, 34.9-54.8 | same | same | same | 0.87 | yes |
| dog **walking on** floor | 19.2-34.2 | dog **on** floor | 19-45.3 | same | close | same | 0.57 | yes |
| sofa **in front of** sofa | 0-61 | (nothing close) |  |  |  |  |  | no |

**Right: 5 of 10.** Written but matching no human relation (12): blanket on floor (0-61); hat on blanket (0-61); adult holding cup (0-19, 27.7-58.3); adult looking at adult (0-19, 23.4-30.2, 38.7-41.5, 44.3-49.4, 53.6-58.3); adult looking at dog (19-23.4); child on blanket (27.7-34.9); cup on table (34.2-61); adult holding child (49.4-54.8); adult touching hat (60-61); child on floor (26.3-27.7); adult touching child (26.3-29.2); adult looking at child (27.7-30.2)
