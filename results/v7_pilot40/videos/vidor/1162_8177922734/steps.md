# Video 1162_8177922734 (vidor, 19.0 s): every step of version 7

**Looks used:** 2 of 4  |  **frames:** 18 of 32  |  **model calls:** 2  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 42.9%, precision 33.3%; exact words: recall 42.9%  |  **version 5 on this video:** lenient recall 42.9%, precision 21.4%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 11 14
- weak peaks (s): 6
- quiet stretches: none
- scene cuts (s): none

## Step 2. The code prepares the start

- backbone frames (s): 0, 3.76, 7.52, 11.28, 15.04, 18.8
- budget: 4 looks and 32 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (6):** 0, 3.8, 7.6, 11.2, 15, 18.8 s  (reported back: 6; reply parsed: True)

**New entities:** E1 = child (young girl in a purple shirt and pink patterned pants); E2 = grass (green grass lawn); E3 = bat (yellow plastic toy bat); E4 = stand (blue and red plastic tee-ball stand); E5 = ball (white plastic ball); E6 = adult (person's hand)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 E5 | E1 standing on E2; E4 on E2; E5 on E4 | E1 holding E3 | - |
| 3.8 | E1 E2 E3 E4 E5 | E1 standing on E2; E4 on E2; E5 on E4 | E1 holding E3; E1 swinging E3 | - |
| 7.6 | E1 E2 E3 E4 | E1 standing on E2; E4 on E2; E3 touching E2 | E1 holding E3 | - |
| 11.2 | E1 E2 E5 E6 | E1 standing on E2 | E6 holding E5 | - |
| 15.0 | E1 E2 E3 E4 E5 | E1 standing on E2; E4 lying on E2; E5 on E2; E3 touching E2 | E1 holding E3 | - |
| 18.8 | E1 E2 E3 E4 E5 | E1 standing on E2; E4 lying on E2; E5 on E2 | E1 holding E3 | - |

**Next move:** look: Check when E1 hits E5 off E4 (around 3.8-7.6s) and what happens around the strong peaks at 11s and 14s (E6 holding E5, E4 falling on E2).

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (child) standing on E2 (grass) | state | 0, 3.8, 7.6, 11.2, 15, 18.8 | 0-19 (confirmed) |
| R2 | E4 (stand) on E2 (grass) | state | 0, 3.8, 7.6 | 0-11.3 (start/end rough) |
| R3 | E5 (ball) on E4 (stand) | state | 0, 3.8 | 0-9.4 (start/end rough) |
| R4 | E1 (child) holding E3 (bat) | action | 0; 3.8; 7.6; 15; 18.8 | 0-1.9 (seen once); 1.9-5.7 (seen once); 5.7-9.4 (seen once); 13.1-16.9 (seen once); 16.9-19 (seen once) |
| R5 | E1 (child) swinging E3 (bat) | action | 3.8 | 1.9-5.7 (seen once) |
| R6 | E3 (bat) touching E2 (grass) | action | 7.6; 15 | 5.7-13.2 (seen once); 9.4-16.9 (seen once) |
| R7 | E6 (adult) holding E5 (ball) | action | 11.2 | 9.4-13.1 (seen once) |
| R8 | E4 (stand) lying on E2 (grass) | state | 15, 18.8 | 11.3-19 (start/end rough) |
| R9 | E5 (ball) on E2 (grass) | state | 15, 18.8 | 13.1-19 (start/end rough) |

**Still open:** R2 0-7.6 s (start/end rough); R3 0-3.8 s (start/end rough); R4 0-0 s (seen once); R4 3.8-3.8 s (seen once); R4 7.6-7.6 s (seen once); R4 15-15 s (seen once); R4 18.8-18.8 s (seen once); R5 3.8-3.8 s (seen once); R6 7.6-7.6 s (seen once); R6 15-15 s (seen once); R7 11.2-11.2 s (seen once); R8 15-18.8 s (start/end rough); R9 15-18.8 s (start/end rough)

**Budget after:** 3 look(s) and 26 frame(s) left

## Look 2 (look)

**Why this look:** Check when E1 hits E5 off E4 (around 3.8-7.6s) and what happens around the strong peaks at 11s and 14s (E6 holding E5, E4 falling on E2).

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 3-7.5 | 6 | When does E1 hit E5 with E3, and when does E5 leave E4? | 3.0-7.5 s, 6 frames |
| B | 10-15 | 6 | When does E6 hold E5, and when does E4 fall onto E2? | 10.0-15.0 s, 6 frames |

**Frames shown (12):** 3, 4, 4.8, 5.6, 6.6, 7.6, 10, 11, 12, 13, 14, 15 s  (reported back: 12; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 3.0 | E1 E2 E3 E4 E5 | E1 standing on E2; E4 on E2; E5 on E4 | E1 holding E3 | - |
| 4.0 | E1 E2 E3 E4 E5 | E1 standing on E2; E4 on E2; E5 on E4 | E1 holding E3; E1 swinging E3 | - |
| 4.8 | E1 E2 E3 E4 | E1 standing on E2; E4 on E2 | E1 holding E3 | - |
| 5.6 | E1 E2 E3 E4 | E1 standing on E2; E4 on E2 | E1 holding E3; E3 touching E2 | - |
| 6.6 | E1 E2 E3 E4 | E1 standing on E2; E4 on E2 | E1 holding E3; E3 touching E2 | - |
| 7.6 | E1 E2 E3 E4 | E1 standing on E2; E4 on E2 | E1 holding E3; E3 touching E2 | - |
| 10.0 | E1 E2 E3 | E1 standing on E2 | E1 holding E3 | - |
| 11.0 | E1 E2 E5 E6 | E1 standing on E2 | E6 holding E5 | - |
| 12.0 | E1 E2 E3 E4 E5 | E1 standing on E2; E4 on E2; E5 on E4 | E1 holding E3 | - |
| 13.0 | E1 E2 E3 E4 E5 | E1 standing on E2; E4 on E2; E5 on E4 | E1 holding E3; E1 swinging E3 | - |
| 14.0 | E1 E2 E3 E4 E5 | E1 standing on E2; E4 lying on E2; E5 on E2 | E1 holding E3; E1 swinging E3 | - |
| 15.0 | E1 E2 E3 E4 E5 | E1 standing on E2; E4 lying on E2; E5 on E2 | E1 holding E3; E3 touching E2 | - |

**Accepted without looking again:** R7: E6 holding E5 is a brief action around 11.0-11.2 s

**Next move:** answer: All key states and actions have been observed and their boundaries are well-established.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (child) standing on E2 (grass) | state | 0, 3, 3.8, 4, 4.8, 5.6, 6.6, 7.6, 10, 11, 11.2, 12, 13, 14, 15, 18.8 | 0-19 (confirmed) |
| R2 | E4 (stand) on E2 (grass) | state | 0, 3, 3.8, 4, 4.8, 5.6, 6.6, 7.6, 12, 13 | 0-13.5 (confirmed) |
| R3 | E5 (ball) on E4 (stand) | state | 0, 3, 3.8, 4, 12, 13 | 0-13.5 (confirmed) |
| R4 | E1 (child) holding E3 (bat) | action | 0, 3, 3.8, 4, 4.8, 5.6, 6.6, 7.6, 10, 12, 13, 14, 15; 18.8 | 0-16.9 (start/end rough); 16.9-19 (seen once) |
| R5 | E1 (child) swinging E3 (bat) | action | 3.8, 4; 13, 14 | 3.4-4.4 (confirmed); 12.5-14.5 (confirmed) |
| R6 | E3 (bat) touching E2 (grass) | action | 5.6, 6.6, 7.6; 15 | 5.2-8.8 (start/end rough); 14.5-16.9 (seen once) |
| R7 | E6 (adult) holding E5 (ball) | action | 11, 11.2 | 10.5-11.6 (confirmed) ACCEPTED: E6 holding E5 is a brief action around 11.0-11.2 s |
| R8 | E4 (stand) lying on E2 (grass) | state | 14, 15, 18.8 | 13.5-19 (confirmed) |
| R9 | E5 (ball) on E2 (grass) | state | 14, 15, 18.8 | 13.5-19 (confirmed) |

**Still open:** R4 0-15 s (start/end rough); R4 18.8-18.8 s (seen once); R6 5.6-7.6 s (start/end rough); R6 15-15 s (seen once)

**Budget after:** 2 look(s) and 14 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| child **standing on** grass | 0-19 |
| stand **on** grass | 0-13.5 |
| ball **on** stand | 0-13.5 |
| child **holding** bat | 0-19 |
| child **swinging** bat | 3.4-4.4, 12.5-14.5 |
| bat **touching** grass | 5.2-8.8, 14.5-16.9 |
| adult **holding** ball | 10.5-11.6 |
| stand **lying on** grass | 13.5-19 |
| ball **on** grass | 13.5-19 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| child **hitting** ball | 3.6-4.6, 12.8-14 | child **swinging** bat | 3.4-4.4, 12.5-14.5 | same | close | different | 0.62 | no |
| ball **on** stand | 0-4, 11-13.6 | ball **on** stand | 0-13.5 | same | same | same | 0.48 | no |
| child **swinging** bat | 0-5 | child **swinging** bat | 3.4-4.4, 12.5-14.5 | same | same | same | 0.14 | no |
| child **holding** bat | 0-19 | child **holding** bat | 0-19 | same | same | same | 1.00 | yes |
| adult **holding** ball | 9.8-11 | adult **holding** ball | 10.5-11.6 | same | same | same | 0.28 | no |
| stand **lying on** grass | 14.4-19 | stand **lying on** grass | 13.5-19 | same | same | same | 0.84 | yes |
| ball **on** grass | 14.4-19 | ball **on** grass | 13.5-19 | same | same | same | 0.84 | yes |

**Right: 3 of 7.** Written but matching no human relation (6): child standing on grass (0-19); stand on grass (0-13.5); ball on stand (0-13.5); child swinging bat (3.4-4.4, 12.5-14.5); bat touching grass (5.2-8.8, 14.5-16.9); adult holding ball (10.5-11.6)
