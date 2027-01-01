# Video 1024_3915869562 (vidor, 39.6 s): every step of version 7

**Looks used:** 3 of 4  |  **frames:** 24 of 32  |  **model calls:** 3  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 36.4%, precision 36.4%; exact words: recall 36.4%  |  **version 5 on this video:** lenient recall 27.3%, precision 20.0%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 0 15 32
- weak peaks (s): 10 26 34
- quiet stretches: none
- scene cuts (s): none

## Step 2. The code prepares the start

- backbone frames (s): 0, 7.88, 15.76, 23.64, 31.52, 39.4
- budget: 4 looks and 32 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (6):** 0, 7.8, 15.8, 23.6, 31.6, 39.4 s  (reported back: 6; reply parsed: True)

**New entities:** E1 = adult (woman in light grey shirt and olive pants crouching on left); E2 = adult (person in grey TUAPA t-shirt and blue jeans on right); E3 = dog (fluffy golden dog lying on its back); E4 = dog (yellow labrador-like dog in background); E5 = dog (small brown and white dog on right); E6 = dog (black dog with red leash on right); E7 = floor (greyish-brown floor); E8 = cart (metal carts in background)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 E5 E6 E7 E8 | E1 on E7; E2 on E7; E3 lying on E7; E4 sitting on E7; E5 standing on E7; E6 standing on E7; E8 on E7 | E1 caressing E3; E2 holding E6 | - |
| 7.8 | E1 E2 E3 E4 E5 E6 E7 E8 | E1 on E7; E2 on E7; E3 lying on E7; E4 sitting on E7; E5 sitting on E7; E6 standing on E7; E8 on E7 | E1 caressing E3; E2 holding E6 | - |
| 15.8 | E1 E2 E3 E4 E5 E6 E7 E8 | E1 on E7; E2 on E7; E3 lying on E7; E4 sitting on E7; E5 lying on E7; E6 standing on E7; E8 on E7 | E1 caressing E3; E2 caressing E3; E2 holding E6 | - |
| 23.6 | E1 E2 E3 E4 E5 E7 E8 | E1 on E7; E2 on E7; E3 lying on E7; E4 sitting on E7; E5 lying on E7; E8 on E7 | E1 caressing E3 | - |
| 31.6 | E1 E3 E4 E7 | E1 on E7; E3 lying on E7; E4 sitting on E7 | E1 caressing E3 | - |
| 39.4 | E1 E2 E3 E4 E7 E8 | E1 on E7; E2 on E7; E3 lying on E7; E4 sitting on E7; E8 on E7 | - | - |

**Next move:** look: Refine when E2 starts and stops caressing E3 around 15.8s, and when E1 stops caressing E3 after 31.6s.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) on E7 (floor) | state | 0, 7.8, 15.8, 23.6, 31.6, 39.4 | 0-39.6 (confirmed) |
| R2 | E2 (adult) on E7 (floor) | state | 0, 7.8, 15.8, 23.6, 39.4 | 0-39.6 (confirmed) |
| R3 | E3 (dog) lying on E7 (floor) | state | 0, 7.8, 15.8, 23.6, 31.6, 39.4 | 0-39.6 (confirmed) |
| R4 | E4 (dog) sitting on E7 (floor) | state | 0, 7.8, 15.8, 23.6, 31.6, 39.4 | 0-39.6 (confirmed) |
| R5 | E5 (dog) standing on E7 (floor) | state | 0 | 0-3.9 (start/end rough) |
| R6 | E6 (dog) standing on E7 (floor) | state | 0, 7.8, 15.8 | 0-19.7 (start/end rough) |
| R7 | E8 (cart) on E7 (floor) | state | 0, 7.8, 15.8, 23.6, 39.4 | 0-39.6 (confirmed) |
| R8 | E1 (adult) caressing E3 (dog) | action | 0; 7.8; 15.8; 23.6; 31.6 | 0-19.7 (seen once); 3.9-23.6 (seen once); 11.8-27.6 (seen once); 19.7-31.5 (seen once); 27.6-35.5 (seen once) |
| R9 | E2 (adult) holding E6 (dog) | action | 0; 7.8; 15.8 | 0-3.9 (seen once); 3.9-11.8 (seen once); 11.8-19.7 (seen once) |
| R10 | E5 (dog) sitting on E7 (floor) | state | 7.8 | 3.9-11.8 (start/end rough) |
| R11 | E5 (dog) lying on E7 (floor) | state | 15.8, 23.6 | 11.8-27.6 (start/end rough) |
| R12 | E2 (adult) caressing E3 (dog) | action | 15.8 | 11.8-19.7 (seen once) |

**Still open:** R5 0-0 s (start/end rough); R6 0-15.8 s (start/end rough); R8 0-0 s (seen once); R8 7.8-7.8 s (seen once); R8 15.8-15.8 s (seen once); R8 23.6-23.6 s (seen once); R8 31.6-31.6 s (seen once); R9 0-0 s (seen once); R9 7.8-7.8 s (seen once); R9 15.8-15.8 s (seen once); R10 7.8-7.8 s (start/end rough); R11 15.8-23.6 s (start/end rough); R12 15.8-15.8 s (seen once)

**Budget after:** 3 look(s) and 26 frame(s) left

## Look 2 (look)

**Why this look:** Refine when E2 starts and stops caressing E3 around 15.8s, and when E1 stops caressing E3 after 31.6s.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 14-18 | 5 | When does E2 start and stop caressing E3? | 14.0-18.0 s, 5 frames |
| B | 31.5-36.5 | 5 | When does E1 stop caressing E3? | 31.5-36.5 s, 5 frames |

**Frames shown (10):** 14, 15, 16, 17, 18, 31.6, 32.8, 34, 35.2, 36.4 s  (reported back: 10; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 14.0 | E1 E2 E3 E4 E6 E7 E8 | E1 on E7; E2 on E7; E3 lying on E7; E4 sitting on E7; E6 standing on E7; E8 on E7 | E1 caressing E3; E2 caressing E3 | - |
| 15.0 | E1 E2 E3 E4 E5 E6 E7 E8 | E1 on E7; E2 on E7; E3 lying on E7; E4 sitting on E7; E6 standing on E7; E8 on E7 | E1 caressing E3; E2 caressing E3 | E5 lying on E7 |
| 16.0 | E1 E2 E3 E4 E5 E6 E7 E8 | E1 on E7; E2 on E7; E3 lying on E7; E4 sitting on E7; E5 lying on E7; E6 standing on E7; E8 on E7 | E1 caressing E3; E2 caressing E3; E2 holding E6 | - |
| 17.0 | E1 E2 E3 E4 E5 E6 E7 E8 | E1 on E7; E2 on E7; E3 lying on E7; E4 sitting on E7; E5 lying on E7; E6 standing on E7; E8 on E7 | E1 caressing E3; E2 holding E6 | - |
| 18.0 | E1 E2 E3 E4 E5 E6 E7 E8 | E1 on E7; E2 on E7; E3 lying on E7; E4 sitting on E7; E5 lying on E7; E6 standing on E7; E8 on E7 | E1 caressing E3; E2 holding E6 | - |
| 31.6 | E1 E3 E4 E7 | E1 on E7; E3 lying on E7; E4 sitting on E7 | E1 caressing E3 | - |
| 32.8 | E1 E2 E3 E4 E7 E8 | E1 on E7; E3 lying on E7; E4 sitting on E7; E8 on E7 | E1 caressing E3 | - |
| 34.0 | E1 E2 E3 E4 E7 E8 | E1 on E7; E3 lying on E7; E4 sitting on E7; E8 on E7 | E1 caressing E3 | - |
| 35.2 | E1 E2 E3 E4 E7 E8 | E1 on E7; E3 lying on E7; E4 sitting on E7; E8 on E7 | E1 caressing E3 | - |
| 36.4 | E1 E3 E4 E6 E7 E8 | E1 on E7; E3 lying on E7; E4 sitting on E7; E8 on E7 | E1 caressing E3 | E6 standing on E7 |

**Next move:** look: Find when E2 starts caressing E3 before 14.0s, and check if E1 stops caressing E3 before the end of the video.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) on E7 (floor) | state | 0, 7.8, 14, 15, 15.8, 16, 17, 18, 23.6, 31.6, 32.8, 34, 35.2, 36.4, 39.4 | 0-39.6 (confirmed) |
| R2 | E2 (adult) on E7 (floor) | state | 0, 7.8, 14, 15, 15.8, 16, 17, 18, 23.6; 39.4 | 0-28.2 (start/end rough); 37.3-39.6 (start/end rough) |
| R3 | E3 (dog) lying on E7 (floor) | state | 0, 7.8, 14, 15, 15.8, 16, 17, 18, 23.6, 31.6, 32.8, 34, 35.2, 36.4, 39.4 | 0-39.6 (confirmed) |
| R4 | E4 (dog) sitting on E7 (floor) | state | 0, 7.8, 14, 15, 15.8, 16, 17, 18, 23.6, 31.6, 32.8, 34, 35.2, 36.4, 39.4 | 0-39.6 (confirmed) |
| R5 | E5 (dog) standing on E7 (floor) | state | 0 | 0-3.9 (start/end rough) |
| R6 | E6 (dog) standing on E7 (floor) | state | 0, 7.8, 14, 15, 15.8, 16, 17, 18 | 0-20.8 (start/end rough) |
| R7 | E8 (cart) on E7 (floor) | state | 0, 7.8, 14, 15, 15.8, 16, 17, 18, 23.6, 32.8, 34, 35.2, 36.4, 39.4 | 0-39.6 (confirmed) |
| R8 | E1 (adult) caressing E3 (dog) | action | 0; 7.8; 14, 15, 15.8, 16, 17, 18; 23.6; 31.6, 32.8, 34, 35.2, 36.4 | 0-19.7 (seen once); 3.9-23.6 (seen once); 10.9-28.7 (start/end rough); 20.8-31.5 (seen once); 27.6-37.9 (start/end rough) |
| R9 | E2 (adult) holding E6 (dog) | action | 0; 7.8; 15.8, 16, 17, 18 | 0-7 (seen once); 3.9-10.9 (seen once); 15.4-20.8 (start/end rough) |
| R10 | E5 (dog) sitting on E7 (floor) | state | 7.8 | 3.9-11.4 (start/end rough) |
| R11 | E5 (dog) lying on E7 (floor) | state | 15.8, 16, 17, 18, 23.6 | 11.8-27.6 (start/end rough) |
| R12 | E2 (adult) caressing E3 (dog) | action | 14, 15, 15.8, 16 | 10.9-16.5 (start/end rough) |

**Still open:** R2 0-23.6 s (start/end rough); R2 39.4-39.4 s (start/end rough); R5 0-0 s (start/end rough); R6 0-18 s (start/end rough); R8 0-0 s (seen once); R8 7.8-7.8 s (seen once); R8 14-18 s (start/end rough); R8 23.6-23.6 s (seen once); R8 31.6-36.4 s (start/end rough); R9 0-0 s (seen once); R9 7.8-7.8 s (seen once); R9 15.8-18 s (start/end rough); R10 7.8-7.8 s (start/end rough); R11 15.8-23.6 s (start/end rough); R12 14-16 s (start/end rough)

**Budget after:** 2 look(s) and 16 frame(s) left

## Look 3 (look)

**Why this look:** Find when E2 starts caressing E3 before 14.0s, and check if E1 stops caressing E3 before the end of the video.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 10.5-14 | 4 | When does E2 start caressing E3? | 10.5-14.0 s, 4 frames |
| B | 36.5-39.4 | 4 | Does E1 stop caressing E3 before the end of the video? | 36.5-39.5 s, 4 frames |

**Frames shown (8):** 10.4, 11.6, 12.8, 14, 36.4, 37.4, 38.4, 39.4 s  (reported back: 8; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 10.4 | E1 E2 E3 E4 E5 E7 E8 | E1 on E7; E2 on E7; E3 lying on E7; E4 sitting on E7; E5 lying on E7; E8 on E7 | E1 caressing E3 | - |
| 11.6 | E1 E2 E3 E4 E7 E8 | E1 on E7; E2 on E7; E3 lying on E7; E4 sitting on E7; E8 on E7 | E1 caressing E3; E2 caressing E3 | - |
| 12.8 | E1 E2 E3 E4 E7 E8 | E1 on E7; E3 lying on E7; E4 sitting on E7; E8 on E7 | E1 caressing E3; E2 caressing E3 | - |
| 14.0 | E1 E2 E3 E4 E6 E7 E8 | E1 on E7; E3 lying on E7; E4 sitting on E7; E8 on E7 | E1 caressing E3; E2 caressing E3 | - |
| 36.4 | E1 E3 E4 E6 E7 E8 | E1 on E7; E3 lying on E7; E4 sitting on E7; E8 on E7 | E1 caressing E3 | - |
| 37.4 | E1 E3 E4 E6 E7 E8 | E1 on E7; E3 lying on E7; E4 sitting on E7; E8 on E7 | - | - |
| 38.4 | E1 E2 E3 E4 E7 E8 | E1 on E7; E2 on E7; E3 lying on E7; E4 sitting on E7; E8 on E7 | - | - |
| 39.4 | E1 E2 E3 E4 E7 E8 | E1 on E7; E2 on E7; E3 lying on E7; E4 sitting on E7; E8 on E7 | - | - |

**Next move:** answer: Both questions are answered: E2 starts caressing E3 between 10.4s and 11.6s, and E1 stops caressing E3 between 36.4s and 37.4s.

**Notebook after look 3:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) on E7 (floor) | state | 0, 7.8, 10.4, 11.6, 12.8, 14, 15, 15.8, 16, 17, 18, 23.6, 31.6, 32.8, 34, 35.2, 36.4, 37.4, 38.4, 39.4 | 0-39.6 (confirmed) |
| R2 | E2 (adult) on E7 (floor) | state | 0, 7.8, 10.4, 11.6; 14, 15, 15.8, 16, 17, 18, 23.6; 38.4, 39.4 | 0-12.2 (confirmed); 13.4-28.2 (start/end rough); 36.8-39.6 (start/end rough) |
| R3 | E3 (dog) lying on E7 (floor) | state | 0, 7.8, 10.4, 11.6, 12.8, 14, 15, 15.8, 16, 17, 18, 23.6, 31.6, 32.8, 34, 35.2, 36.4, 37.4, 38.4, 39.4 | 0-39.6 (confirmed) |
| R4 | E4 (dog) sitting on E7 (floor) | state | 0, 7.8, 10.4, 11.6, 12.8, 14, 15, 15.8, 16, 17, 18, 23.6, 31.6, 32.8, 34, 35.2, 36.4, 37.4, 38.4, 39.4 | 0-39.6 (confirmed) |
| R5 | E5 (dog) standing on E7 (floor) | state | 0 | 0-3.9 (start/end rough) |
| R6 | E6 (dog) standing on E7 (floor) | state | 0, 7.8, 14, 15, 15.8, 16, 17, 18 | 0-27.7 (start/end rough) |
| R7 | E8 (cart) on E7 (floor) | state | 0, 7.8, 10.4, 11.6, 12.8, 14, 15, 15.8, 16, 17, 18, 23.6, 32.8, 34, 35.2, 36.4, 37.4, 38.4, 39.4 | 0-39.6 (confirmed) |
| R8 | E1 (adult) caressing E3 (dog) | action | 0; 7.8, 10.4, 11.6, 12.8, 14, 15, 15.8, 16, 17, 18; 23.6; 31.6, 32.8, 34, 35.2, 36.4 | 0-18.7 (seen once); 3.9-27.7 (start/end rough); 20.8-30.5 (seen once); 27.6-36.9 (start/end rough) |
| R9 | E2 (adult) holding E6 (dog) | action | 0; 7.8; 15.8, 16, 17, 18 | 0-7 (seen once); 3.9-10.9 (seen once); 15.4-20.8 (start/end rough) |
| R10 | E5 (dog) sitting on E7 (floor) | state | 7.8 | 3.9-9.1 (start/end rough) |
| R11 | E5 (dog) lying on E7 (floor) | state | 10.4, 15.8, 16, 17, 18, 23.6 | 9.1-27.6 (start/end rough) |
| R12 | E2 (adult) caressing E3 (dog) | action | 11.6, 12.8, 14, 15, 15.8, 16 | 11-16.5 (confirmed) |

**Still open:** R2 14-23.6 s (start/end rough); R2 38.4-39.4 s (start/end rough); R5 0-0 s (start/end rough); R6 0-18 s (start/end rough); R8 0-0 s (seen once); R8 7.8-18 s (start/end rough); R8 23.6-23.6 s (seen once); R8 31.6-36.4 s (start/end rough); R9 0-0 s (seen once); R9 7.8-7.8 s (seen once); R9 15.8-18 s (start/end rough); R10 7.8-7.8 s (start/end rough); R11 10.4-23.6 s (start/end rough)

**Budget after:** 1 look(s) and 8 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| adult **on** floor | 0-39.6 |
| adult **on** floor | 0-28.2, 36.8-39.6 |
| dog **lying on** floor | 0-39.6 |
| dog **sitting on** floor | 0-39.6 |
| dog **standing on** floor | 0-27.7 |
| cart **on** floor | 0-39.6 |
| adult **caressing** dog | 0-36.9 |
| adult **holding** dog | 0-10.9, 15.4-20.8 |
| dog **sitting on** floor | 3.9-9.1 |
| dog **lying on** floor | 9.1-27.6 |
| adult **caressing** dog | 11-16.5 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| adult **caressing** dog | 11.4-16.8 | adult **caressing** dog | 0-36.9, 11-16.5 | same | same | same | 0.15 | no |
| dog **sitting on** floor | 0-39.6 | dog **lying on** floor | 0-39.6, 9.1-27.6 | same | close | same | 1.00 | yes |
| dog **in front of** adult | 0-39.6 | (nothing close) |  |  |  |  |  | no |
| dog **in front of** dog | 0-39.6 | (nothing close) |  |  |  |  |  | no |
| dog **in front of** dog | 0-39.6 | (nothing close) |  |  |  |  |  | no |
| dog **lying on** floor | 0-39.6 | dog **lying on** floor | 0-39.6, 9.1-27.6 | same | same | same | 1.00 | yes |
| dog **in front of** dog | 0-39.6 | (nothing close) |  |  |  |  |  | no |
| adult **caressing** dog | 0-39.6 | adult **caressing** dog | 0-36.9, 11-16.5 | same | same | same | 0.93 | yes |
| adult **in front of** dog | 0-39.6 | adult **caressing** dog | 0-36.9, 11-16.5 | same | different | same | 0.93 | no |
| adult **in front of** adult | 0-39.6 | (nothing close) |  |  |  |  |  | no |
| adult **in front of** dog | 0-39.6 | adult **caressing** dog | 0-36.9, 11-16.5 | same | different | same | 0.93 | no |

**Right: 3 of 11.** Written but matching no human relation (5): adult on floor (0-39.6, 0-28.2, 36.8-39.6); dog sitting on floor (0-39.6, 3.9-9.1); dog standing on floor (0-27.7); cart on floor (0-39.6); adult holding dog (0-10.9, 15.4-20.8)
