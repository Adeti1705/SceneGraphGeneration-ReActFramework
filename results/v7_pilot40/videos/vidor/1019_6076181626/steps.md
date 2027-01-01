# Video 1019_6076181626 (vidor, 46.4 s): every step of version 7

**Looks used:** 2 of 4  |  **frames:** 19 of 35  |  **model calls:** 2  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 40.0%, precision 25.0%; exact words: recall 20.0%  |  **version 5 on this video:** lenient recall 40.0%, precision 23.5%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 4 17
- weak peaks (s): none
- quiet stretches: 27-38 s
- scene cuts (s): none

## Step 2. The code prepares the start

- backbone frames (s): 0, 7.7, 15.4, 23.1, 30.8, 38.5, 46.2
- budget: 4 looks and 35 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (7):** 0, 7.6, 15.4, 23.2, 30.8, 38.4, 46.2 s  (reported back: 7; reply parsed: True)

**New entities:** E1 = cat (black and white cat); E2 = cat (black cat with a collar); E3 = box (brown cardboard box); E4 = toy (fuzzy cat wand toy); E5 = floor (grey carpeted floor and tiled floor); E6 = wall (white wall)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 E5 E6 | E1 on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E2 touching E3; E1 playing with E4 | - |
| 7.6 | E1 E2 E3 E4 E5 E6 | E1 lying on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E2 looking at E4 | - |
| 15.4 | E1 E2 E3 E4 E5 E6 | E1 lying on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E1 touching E4; E2 looking at E4 | - |
| 23.2 | E1 E2 E3 E4 E5 E6 | E1 lying on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E2 touching E4; E1 looking at E4 | - |
| 30.8 | E1 E2 E3 E4 E5 E6 | E1 on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E2 looking at E4 | - |
| 38.4 | E1 E2 E3 E4 E5 E6 | E1 on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E2 looking at E4; E1 touching E3 | - |
| 46.2 | E1 E4 E5 E6 | E1 on E5; E1 next to E6 | E1 looking at E4 | - |

**Next move:** look: Check the strong peaks at 4s and 17s, and the transition between 38.4s and 46.2s.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (cat) on E5 (floor) | state | 0; 30.8, 38.4, 46.2 | 0-3.8 (start/end rough); 27-46.4 (start/end rough) |
| R2 | E2 (cat) on E5 (floor) | state | 0, 7.6, 15.4, 23.2, 30.8, 38.4 | 0-42.3 (start/end rough) |
| R3 | E3 (box) on E5 (floor) | state | 0, 7.6, 15.4, 23.2, 30.8, 38.4 | 0-42.3 (start/end rough) |
| R4 | E3 (box) next to E6 (wall) | state | 0, 7.6, 15.4, 23.2, 30.8, 38.4 | 0-42.3 (start/end rough) |
| R5 | E1 (cat) next to E3 (box) | state | 0, 7.6, 15.4, 23.2, 30.8, 38.4 | 0-42.3 (start/end rough) |
| R6 | E2 (cat) next to E3 (box) | state | 0, 7.6, 15.4, 23.2, 30.8, 38.4 | 0-42.3 (start/end rough) |
| R7 | E2 (cat) touching E3 (box) | action | 0 | 0-3.8 (seen once) |
| R8 | E1 (cat) playing with E4 (toy) | action | 0 | 0-3.8 (seen once) |
| R9 | E1 (cat) lying on E5 (floor) | state | 7.6, 15.4, 23.2 | 3.8-27 (start/end rough) |
| R10 | E2 (cat) looking at E4 (toy) | action | 7.6; 15.4; 30.8; 38.4 | 3.8-15.4 (seen once); 7.7-19.3 (seen once); 27-34.6 (seen once); 30.8-42.3 (seen once) |
| R11 | E1 (cat) touching E4 (toy) | action | 15.4 | 11.5-19.3 (seen once) |
| R12 | E2 (cat) touching E4 (toy) | action | 23.2 | 19.3-27 (seen once) |
| R13 | E1 (cat) looking at E4 (toy) | action | 23.2; 46.2 | 19.3-27 (seen once); 42.3-46.4 (seen once) |
| R14 | E1 (cat) touching E3 (box) | action | 38.4 | 34.6-42.3 (seen once) |
| R15 | E1 (cat) next to E6 (wall) | state | 46.2 | 42.3-46.4 (start/end rough) |

**Still open:** R1 0-0 s (start/end rough); R1 30.8-46.2 s (start/end rough); R2 0-38.4 s (start/end rough); R3 0-38.4 s (start/end rough); R4 0-38.4 s (start/end rough); R5 0-38.4 s (start/end rough); R6 0-38.4 s (start/end rough); R7 0-0 s (seen once); R8 0-0 s (seen once); R9 7.6-23.2 s (start/end rough); R10 7.6-7.6 s (seen once); R10 15.4-15.4 s (seen once); R10 30.8-30.8 s (seen once); R10 38.4-38.4 s (seen once); R11 15.4-15.4 s (seen once); R12 23.2-23.2 s (seen once); R13 23.2-23.2 s (seen once); R13 46.2-46.2 s (seen once); R14 38.4-38.4 s (seen once); R15 46.2-46.2 s (start/end rough)

**Budget after:** 3 look(s) and 28 frame(s) left

## Look 2 (look)

**Why this look:** Check the strong peaks at 4s and 17s, and the transition between 38.4s and 46.2s.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 2-6 | 4 | What happens around the 4s peak with E1, E2, and E4? | 2.0-6.0 s, 4 frames |
| B | 15-19 | 4 | What happens around the 17s peak with E1, E2, and E4? | 15.0-19.0 s, 4 frames |
| C | 39-45 | 4 | When do E2 and E3 leave the view? | 39.0-45.0 s, 4 frames |

**Frames shown (12):** 2, 3.4, 4.6, 6, 15, 16.4, 17.6, 19, 39, 41, 43, 45 s  (reported back: 12; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 2.0 | E1 E2 E3 E4 E5 E6 | E1 on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E2 touching E3; E2 playing with E4 | - |
| 3.4 | E1 E2 E3 E4 E5 E6 | E1 on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E2 touching E3; E1 playing with E4; E2 looking at E4 | - |
| 4.6 | E1 E2 E3 E4 E5 E6 | E1 on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E2 touching E3; E1 looking at E4; E2 looking at E4 | - |
| 6.0 | E1 E2 E3 E5 E6 | E1 on E5; E1 lying on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E2 touching E3 | - |
| 15.0 | E1 E2 E3 E4 E5 E6 | E1 on E5; E1 lying on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E2 touching E3; E1 touching E4; E2 looking at E4 | - |
| 16.4 | E1 E2 E3 E4 E5 E6 | E1 on E5; E1 lying on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E2 touching E3; E1 looking at E4; E2 looking at E4 | - |
| 17.6 | E1 E2 E3 E4 E5 E6 | E1 on E5; E1 lying on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E1 touching E4; E2 looking at E4 | - |
| 19.0 | E1 E2 E3 E4 E5 E6 | E1 on E5; E1 lying on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E2 touching E3; E1 touching E4 | - |
| 39.0 | E1 E2 E3 E4 E5 E6 | E1 on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3; E2 next to E3 | E2 touching E3; E2 touching E4 | - |
| 41.0 | E3 E5 E6 | E3 on E5; E3 next to E6 | - | - |
| 43.0 | E1 E2 E3 E4 E5 E6 | E1 on E5; E2 on E5; E3 on E5; E3 next to E6; E1 next to E3 | E2 touching E4 | - |
| 45.0 | E1 E3 E4 E5 E6 | E1 on E5; E1 next to E6; E3 on E5 | E1 looking at E4 | - |

**Accepted without looking again:** R7: brief paw touch on the box; R8: brief play with the wand toy; R10: brief glances at the moving toy; R11: brief paw touch on the toy; R12: brief paw touch on the toy; R13: brief glances at the moving toy; R14: brief paw touch on the box

**Next move:** answer: All strong peaks and the end of the video have been inspected, and the main states and actions are well-established.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (cat) on E5 (floor) | state | 0, 2, 3.4, 4.6, 6; 15; 16.4, 17.6, 19; 30.8, 38.4, 39, 43, 45, 46.2 | 0-6.8 (confirmed); 11.3-15.2 (start/end rough); 15.9-21.1 (start/end rough); 27-46.4 (start/end rough) |
| R2 | E2 (cat) on E5 (floor) | state | 0, 2, 3.4, 4.6, 6, 7.6, 15, 15.4, 16.4, 17.6, 19, 23.2, 30.8, 38.4, 39, 43 | 0-44 (confirmed) |
| R3 | E3 (box) on E5 (floor) | state | 0, 2, 3.4, 4.6, 6, 7.6, 15, 15.4, 16.4, 17.6, 19, 23.2, 30.8, 38.4, 39, 41, 43, 45 | 0-45.6 (confirmed) |
| R4 | E3 (box) next to E6 (wall) | state | 0, 2, 3.4, 4.6, 6, 7.6, 15, 15.4, 16.4, 17.6, 19, 23.2, 30.8, 38.4, 39, 41, 43 | 0-44 (confirmed) |
| R5 | E1 (cat) next to E3 (box) | state | 0, 2, 3.4, 4.6, 6, 7.6, 15, 15.4, 16.4, 17.6, 19, 23.2, 30.8, 38.4, 39, 43 | 0-44 (confirmed) |
| R6 | E2 (cat) next to E3 (box) | state | 0, 2, 3.4, 4.6, 6, 7.6, 15, 15.4, 16.4, 17.6, 19, 23.2, 30.8, 38.4, 39 | 0-41 (start/end rough) |
| R7 | E2 (cat) touching E3 (box) | action | 0, 2, 3.4, 4.6, 6; 15; 16.4; 19; 39 | 0-6.8 (confirmed); 11.3-15.2 (seen once); 15.9-17 (seen once); 18.3-21.1 (seen once); 38.7-41 (seen once) ACCEPTED: brief paw touch on the box |
| R8 | E1 (cat) playing with E4 (toy) | action | 0; 3.4 | 0-1 (seen once); 2.7-4 (seen once) ACCEPTED: brief play with the wand toy |
| R9 | E1 (cat) lying on E5 (floor) | state | 6, 7.6, 15, 15.4, 16.4, 17.6, 19, 23.2 | 5.3-27 (start/end rough) |
| R10 | E2 (cat) looking at E4 (toy) | action | 3.4, 4.6, 7.6; 15, 15.4, 16.4, 17.6; 30.8; 38.4 | 2.7-13.3 (start/end rough); 8.5-18.3 (start/end rough); 27-34.9 (seen once); 30.8-38.7 (seen once) ACCEPTED: brief glances at the moving toy |
| R11 | E1 (cat) touching E4 (toy) | action | 15, 15.4; 17.6, 19 | 11.3-15.9 (start/end rough); 17-21.1 (start/end rough) ACCEPTED: brief paw touch on the toy |
| R12 | E2 (cat) touching E4 (toy) | action | 23.2; 39; 43 | 21.1-27 (seen once); 38.7-40 (seen once); 40.7-44 (seen once) ACCEPTED: brief paw touch on the toy |
| R13 | E1 (cat) looking at E4 (toy) | action | 4.6; 16.4; 23.2; 45, 46.2 | 4-6.1 (seen once); 15.9-17 (seen once); 21.1-27 (seen once); 44-46.4 (confirmed) ACCEPTED: brief glances at the moving toy |
| R14 | E1 (cat) touching E3 (box) | action | 38.4 | 34.6-38.7 (seen once) ACCEPTED: brief paw touch on the box |
| R15 | E1 (cat) next to E6 (wall) | state | 45, 46.2 | 44-46.4 (confirmed) |
| R16 | E2 (cat) playing with E4 (toy) | action | 2 | 1-2.7 (seen once) |

**Still open:** R1 15-15 s (start/end rough); R1 16.4-19 s (start/end rough); R1 30.8-46.2 s (start/end rough); R6 0-39 s (start/end rough); R9 6-23.2 s (start/end rough); R16 2-2 s (seen once)

**Budget after:** 2 look(s) and 16 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| cat **on** floor | 0-6.8, 11.3-21.1, 27-46.4 |
| cat **on** floor | 0-44 |
| box **on** floor | 0-45.6 |
| box **next to** wall | 0-44 |
| cat **next to** box | 0-44 |
| cat **next to** box | 0-41 |
| cat **touching** box | 0-6.8, 11.3-21.1, 38.7-41 |
| cat **playing with** toy | 0-1, 2.7-4 |
| cat **lying on** floor | 5.3-27 |
| cat **looking at** toy | 2.7-18.3, 27-38.7 |
| cat **touching** toy | 11.3-21.1 |
| cat **touching** toy | 21.1-27, 38.7-44 |
| cat **looking at** toy | 4-6.1, 15.9-17, 21.1-27, 44-46.4 |
| cat **touching** box | 34.6-38.7 |
| cat **next to** wall | 44-46.4 |
| cat **playing with** toy | 1-2.7 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| cat **walking on** mat | 39.8-41.2 | cat **on** floor | 0-6.8, 11.3-21.1, 27-46.4, 0-44 | same | close | close | 0.03 | no |
| box **on** mat | 0-46.4 | box **on** floor | 0-45.6 | same | same | close | 0.98 | yes |
| adult **holding** toy | 0-46.4 | (nothing close) |  |  |  |  |  | no |
| cat **playing with** toy | 2.4-39.8, 43.2-44 | cat **touching** toy | 11.3-21.1, 21.1-27, 38.7-44 | same | close | same | 0.42 | no |
| cat **in** box | 0.4-2.4, 32-33.2 | cat **touching** box | 0-6.8, 11.3-21.1, 38.7-41, 34.6-38.7 | same | different | same | 0.08 | no |
| cat **lying on** mat | 4.6-26.4 | cat **lying on** floor | 5.3-27 | same | same | close | 0.94 | yes |
| cat **playing with** toy | 0-43.2 | cat **touching** toy | 11.3-21.1, 21.1-27, 38.7-44 | same | close | same | 0.46 | no |
| box **next to** wall | 0-44 | box **next to** wall | 0-44 | same | same | same | 1.00 | yes |
| cat **next to** box | 0-37.8 | cat **next to** box | 0-44, 0-41 | same | same | same | 0.86 | yes |
| cat **sitting on** floor | 41.2-44.2 | cat **on** floor | 0-6.8, 11.3-21.1, 27-46.4, 0-44 | same | close | same | 0.06 | no |

**Right: 4 of 10.** Written but matching no human relation (6): cat on floor (0-6.8, 11.3-21.1, 27-46.4, 0-44); cat touching box (0-6.8, 11.3-21.1, 38.7-41, 34.6-38.7); cat playing with toy (0-1, 2.7-4, 1-2.7); cat looking at toy (2.7-18.3, 27-38.7, 4-6.1, 15.9-17, 21.1-27, 44-46.4); cat touching toy (11.3-21.1, 21.1-27, 38.7-44); cat next to wall (44-46.4)
