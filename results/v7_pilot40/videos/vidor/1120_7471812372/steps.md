# Video 1120_7471812372 (vidor, 57.2 s): every step of version 7

**Looks used:** 3 of 4  |  **frames:** 35 of 39  |  **model calls:** 3  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 14.3%, precision 11.1%; exact words: recall 14.3%  |  **version 5 on this video:** lenient recall 28.6%, precision 25.0%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 2 21 29 38 40
- weak peaks (s): 5 10
- quiet stretches: 45-53 s
- scene cuts (s): 2 22

## Step 2. The code prepares the start

- backbone frames (s): 0, 8.14, 16.29, 24.43, 32.57, 40.71, 48.86, 57
- budget: 4 looks and 39 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (8):** 0, 8.2, 16.2, 24.4, 32.6, 40.8, 48.8, 57 s  (reported back: 8; reply parsed: True)

**New entities:** E1 = adult (person in a red shirt and green pants); E2 = dog (black and white puppy); E3 = toy (blue toy); E4 = wall (white brick wall); E5 = bag (white waist pouch)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E3; E2 playing with E3; E2 touching E1 | - |
| 8.2 | E1 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 touching E5 | - |
| 16.2 | E1 E2 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E3; E1 touching E2 | - |
| 24.4 | E1 E2 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 touching E5; E2 touching E1 | - |
| 32.6 | E1 E2 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 caressing E2; E2 touching E1 | - |
| 40.8 | E1 E2 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E3 | - |
| 48.8 | E1 E2 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E3; E1 touching E2; E2 playing with E3 | - |
| 57.0 | E1 E2 E3 E4 | E1 in front of E4 | E1 holding E2; E2 playing with E3 | - |

**Next move:** look: Check the strong peaks at 2s, 21s, 29s, 38s, and 40s to bound the actions.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) in front of E4 (wall) | state | 0, 8.2, 16.2, 24.4, 32.6, 40.8, 48.8, 57 | 0-57.2 (confirmed) |
| R2 | E1 (adult) wearing E5 (bag) | state | 0, 8.2, 16.2, 24.4, 32.6, 40.8, 48.8 | 0-52.9 (start/end rough) |
| R3 | E1 (adult) holding E3 (toy) | action | 0; 16.2; 40.8; 48.8 | 0-28.5 (seen once); 12.2-36.6 (seen once); 36.7-48.9 (seen once); 44.8-52.9 (seen once) |
| R4 | E2 (dog) playing with E3 (toy) | action | 0; 48.8; 57 | 0-8.1 (seen once); 44.8-52.9 (seen once); 48.9-57.2 (seen once) |
| R5 | E2 (dog) touching E1 (adult) | action | 0; 24.4; 32.6 | 0-8.1 (seen once); 20.3-32.6 (seen once); 24.4-36.7 (seen once) |
| R6 | E1 (adult) touching E5 (bag) | action | 8.2; 24.4 | 4.1-12.2 (seen once); 20.3-28.5 (seen once) |
| R7 | E1 (adult) touching E2 (dog) | action | 16.2; 48.8 | 8.1-20.3 (seen once); 44.8-52.9 (seen once) |
| R8 | E1 (adult) caressing E2 (dog) | action | 32.6 | 28.5-36.7 (seen once) |
| R9 | E1 (adult) holding E2 (dog) | action | 57 | 52.9-57.2 (seen once) |

**Still open:** R2 0-48.8 s (start/end rough); R3 0-0 s (seen once); R3 16.2-16.2 s (seen once); R3 40.8-40.8 s (seen once); R3 48.8-48.8 s (seen once); R4 0-0 s (seen once); R4 48.8-48.8 s (seen once); R4 57-57 s (seen once); R5 0-0 s (seen once); R5 24.4-24.4 s (seen once); R5 32.6-32.6 s (seen once); R6 8.2-8.2 s (seen once); R6 24.4-24.4 s (seen once); R7 16.2-16.2 s (seen once); R7 48.8-48.8 s (seen once); R8 32.6-32.6 s (seen once); R9 57-57 s (seen once)

**Budget after:** 3 look(s) and 31 frame(s) left

## Look 2 (look)

**Why this look:** Check the strong peaks at 2s, 21s, 29s, 38s, and 40s to bound the actions.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 1-4 | 4 | What happens around the 2s peak/cut? | 1.0-4.0 s, 4 frames |
| B | 20-23.5 | 4 | What happens around the 21s peak and 22s cut? | 20.0-23.5 s, 4 frames |
| C | 28-31 | 4 | When does E1 start caressing E2 around 29s? | 28.0-31.0 s, 4 frames |
| D | 37-42 | 5 | What happens with E1, E2, and E3 around 38-40s? | 37.0-42.0 s, 5 frames |

**Frames shown (17):** 1, 2, 3, 4, 20, 21.2, 22.4, 23.6, 28, 29, 30, 31, 37, 38.2, 39.6, 40.8, 42 s  (reported back: 17; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 1.0 | E1 E2 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E3; E2 playing with E3; E2 touching E1 | - |
| 2.0 | E1 E2 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E3; E2 playing with E3 | - |
| 3.0 | E1 E4 E5 | E1 in front of E4; E1 wearing E5 | - | - |
| 4.0 | E1 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E3 | - |
| 20.0 | E1 E2 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E3; E2 playing with E3 | - |
| 21.2 | E1 E2 E4 E5 | E1 in front of E4; E1 wearing E5 | - | E1 touching E2 |
| 22.4 | E1 E2 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 touching E2 | - |
| 23.6 | E1 E2 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 touching E2 | - |
| 28.0 | E1 E2 E4 E5 | E1 in front of E4; E1 wearing E5 | E2 touching E1 | - |
| 29.0 | E1 E2 E4 E5 | E1 in front of E4; E1 wearing E5 | E2 touching E1 | - |
| 30.0 | E1 E2 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 caressing E2; E1 touching E2 | - |
| 31.0 | E1 E2 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 caressing E2; E1 touching E2 | - |
| 37.0 | E1 E2 E4 E5 | E1 in front of E4; E1 wearing E5 | - | - |
| 38.2 | E1 E4 E5 | E1 in front of E4; E1 wearing E5 | - | - |
| 39.6 | E1 E2 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E3 | - |
| 40.8 | E1 E2 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E3 | - |
| 42.0 | E1 E2 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E3; E2 playing with E3; E2 touching E1 | - |

**Next move:** look: Check the remaining open actions around 48.8s and 57s, and confirm R2 (E1 wearing E5) at the end of the video.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) in front of E4 (wall) | state | 0, 1, 2, 3, 4, 8.2, 16.2, 20, 21.2, 22.4, 23.6, 24.4, 28, 29, 30, 31, 32.6, 37, 38.2, 39.6, 40.8, 42, 48.8, 57 | 0-57.2 (confirmed) |
| R2 | E1 (adult) wearing E5 (bag) | state | 0, 1, 2, 3, 4, 8.2, 16.2, 20, 21.2, 22.4, 23.6, 24.4, 28, 29, 30, 31, 32.6, 37, 38.2, 39.6, 40.8, 42, 48.8 | 0-52.9 (start/end rough) |
| R3 | E1 (adult) holding E3 (toy) | action | 0, 1, 2, 4; 16.2; 20; 39.6, 40.8, 42; 48.8 | 0-30.5 (start/end rough); 12.2-36.6 (seen once); 18.1-38.5 (seen once); 38.9-49.5 (start/end rough); 45.4-52.9 (seen once) |
| R4 | E2 (dog) playing with E3 (toy) | action | 0, 1, 2; 20; 42; 48.8; 57 | 0-9.1 (start/end rough); 18.1-29.8 (seen once); 41.4-45.4 (seen once); 44.8-52.9 (seen once); 48.9-57.2 (seen once) |
| R5 | E2 (dog) touching E1 (adult) | action | 0, 1; 24.4; 28, 29; 32.6; 42 | 0-1.5 (confirmed); 24-27.2 (seen once); 25.8-29.5 (start/end rough); 31.8-34.8 (seen once); 41.4-45.4 (seen once) |
| R6 | E1 (adult) touching E5 (bag) | action | 8.2; 24.4 | 6.1-12.2 (seen once); 24-26.2 (seen once) |
| R7 | E1 (adult) touching E2 (dog) | action | 16.2; 22.4, 23.6; 30, 31; 48.8 | 9.1-18.1 (seen once); 21.2-24 (start/end rough); 29.5-31.8 (confirmed); 45.4-52.9 (seen once) |
| R8 | E1 (adult) caressing E2 (dog) | action | 30, 31, 32.6 | 29.5-34.8 (start/end rough) |
| R9 | E1 (adult) holding E2 (dog) | action | 57 | 52.9-57.2 (seen once) |

**Still open:** R2 0-48.8 s (start/end rough); R3 0-4 s (start/end rough); R3 16.2-16.2 s (seen once); R3 20-20 s (seen once); R3 39.6-42 s (start/end rough); R3 48.8-48.8 s (seen once); R4 0-2 s (start/end rough); R4 20-20 s (seen once); R4 42-42 s (seen once); R4 48.8-48.8 s (seen once); R4 57-57 s (seen once); R5 24.4-24.4 s (seen once); R5 28-29 s (start/end rough); R5 32.6-32.6 s (seen once); R5 42-42 s (seen once); R6 8.2-8.2 s (seen once); R6 24.4-24.4 s (seen once); R7 16.2-16.2 s (seen once); R7 22.4-23.6 s (start/end rough); R7 48.8-48.8 s (seen once); R8 30-32.6 s (start/end rough); R9 57-57 s (seen once)

**Budget after:** 2 look(s) and 14 frame(s) left

## Look 3 (look)

**Why this look:** Check the remaining open actions around 48.8s and 57s, and confirm R2 (E1 wearing E5) at the end of the video.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 47-51 | 5 | What happens around 48.8s with E1, E2, and E3? | 47.0-51.0 s, 5 frames |
| B | 54-57 | 5 | When does E1 hold E2, does E2 play with E3, and is E1 still wearing E5? | 54.0-57.2 s, 5 frames |

**Frames shown (10):** 47, 48, 49, 50, 51, 54, 54.8, 55.6, 56.2, 57 s  (reported back: 10; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 47.0 | E1 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | - | - |
| 48.0 | E1 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 touching E5 | - |
| 49.0 | E1 E2 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 touching E2; E2 playing with E3 | - |
| 50.0 | E1 E4 E5 | E1 in front of E4; E1 wearing E5 | - | - |
| 51.0 | E1 E4 E5 | E1 in front of E4; E1 wearing E5 | - | - |
| 54.0 | E1 E2 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E2; E2 playing with E3 | - |
| 54.8 | E1 E2 E3 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E2; E2 playing with E3 | - |
| 55.6 | E1 E2 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E2 | - |
| 56.2 | E1 E2 E4 E5 | E1 in front of E4; E1 wearing E5 | E1 holding E2 | - |
| 57.0 | E1 E2 E3 E4 | E1 in front of E4 | E1 holding E2; E2 playing with E3 | - |

**Accepted without looking again:** R2: E1 is wearing E5 throughout the video up to 56.2s (out of frame at 57.0s).; R9: E1 holding E2 is confirmed from 54.0s to 57.0s.

**Next move:** answer: The main states and actions across the video are now well-covered, and only 4 frames remain in the budget.

**Notebook after look 3:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) in front of E4 (wall) | state | 0, 1, 2, 3, 4, 8.2, 16.2, 20, 21.2, 22.4, 23.6, 24.4, 28, 29, 30, 31, 32.6, 37, 38.2, 39.6, 40.8, 42, 47, 48, 48.8, 49, 50, 51, 54, 54.8, 55.6, 56.2, 57 | 0-57.2 (confirmed) |
| R2 | E1 (adult) wearing E5 (bag) | state | 0, 1, 2, 3, 4, 8.2, 16.2, 20, 21.2, 22.4, 23.6, 24.4, 28, 29, 30, 31, 32.6, 37, 38.2, 39.6, 40.8, 42, 47, 48, 48.8, 49, 50, 51, 54, 54.8, 55.6, 56.2 | 0-56.6 (confirmed) ACCEPTED: E1 is wearing E5 throughout the video up to 56.2s (out of frame at 57.0s). |
| R3 | E1 (adult) holding E3 (toy) | action | 0, 1, 2, 4; 16.2; 20; 39.6, 40.8, 42; 48.8 | 0-25.5 (start/end rough); 12.2-31.6 (seen once); 18.1-33.5 (seen once); 38.9-44.5 (start/end rough); 48.4-48.9 (seen once) |
| R4 | E2 (dog) playing with E3 (toy) | action | 0, 1, 2; 20; 42; 48.8, 49; 54, 54.8, 57 | 0-9.1 (start/end rough); 18.1-29.8 (seen once); 41.4-44.5 (seen once); 44.8-49.5 (start/end rough); 47.4-57.2 (start/end rough) |
| R5 | E2 (dog) touching E1 (adult) | action | 0, 1; 24.4; 28, 29; 32.6; 42 | 0-1.5 (confirmed); 24-27.2 (seen once); 25.8-29.5 (start/end rough); 31.8-34.8 (seen once); 41.4-45.4 (seen once) |
| R6 | E1 (adult) touching E5 (bag) | action | 8.2; 24.4; 48 | 6.1-12.2 (seen once); 24-26.2 (seen once); 47.5-48.4 (seen once) |
| R7 | E1 (adult) touching E2 (dog) | action | 16.2; 22.4, 23.6; 30, 31; 48.8, 49 | 9.1-18.1 (seen once); 21.2-24 (start/end rough); 29.5-31.8 (confirmed); 45.4-51.5 (start/end rough) |
| R8 | E1 (adult) caressing E2 (dog) | action | 30, 31, 32.6 | 29.5-34.8 (start/end rough) |
| R9 | E1 (adult) holding E2 (dog) | action | 54, 54.8, 55.6, 56.2, 57 | 51.5-57.2 (start/end rough) ACCEPTED: E1 holding E2 is confirmed from 54.0s to 57.0s. |

**Still open:** R3 0-4 s (start/end rough); R3 16.2-16.2 s (seen once); R3 20-20 s (seen once); R3 39.6-42 s (start/end rough); R3 48.8-48.8 s (seen once); R4 0-2 s (start/end rough); R4 20-20 s (seen once); R4 42-42 s (seen once); R4 48.8-49 s (start/end rough); R4 54-57 s (start/end rough); R5 24.4-24.4 s (seen once); R5 28-29 s (start/end rough); R5 32.6-32.6 s (seen once); R5 42-42 s (seen once); R6 8.2-8.2 s (seen once); R6 24.4-24.4 s (seen once); R6 48-48 s (seen once); R7 16.2-16.2 s (seen once); R7 22.4-23.6 s (start/end rough); R7 48.8-49 s (start/end rough); R8 30-32.6 s (start/end rough)

**Budget after:** 1 look(s) and 4 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| adult **in front of** wall | 0-57.2 |
| adult **wearing** bag | 0-56.6 |
| adult **holding** toy | 0-33.5, 38.9-44.5, 48.4-48.9 |
| dog **playing with** toy | 0-9.1, 18.1-29.8, 41.4-57.2 |
| dog **touching** adult | 0-1.5, 24-29.5, 31.8-34.8, 41.4-45.4 |
| adult **touching** bag | 6.1-12.2, 24-26.2, 47.5-48.4 |
| adult **touching** dog | 9.1-18.1, 21.2-24, 29.5-31.8, 45.4-51.5 |
| adult **caressing** dog | 29.5-34.8 |
| adult **holding** dog | 51.5-57.2 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| adult **carrying** bag | 0-57.2 | adult **touching** bag | 6.1-12.2, 24-26.2, 47.5-48.4 | same | close | same | 0.16 | no |
| adult **playing with** dog | 0-57.2 | adult **touching** dog | 9.1-18.1, 21.2-24, 29.5-31.8, 45.4-51.5 | same | close | same | 0.35 | no |
| adult **holding** toy | 0.4-2.2, 3.8-7, 11.6-21, 39.4-43 | adult **holding** toy | 0-33.5, 38.9-44.5, 48.4-48.9 | same | same | same | 0.45 | no |
| adult **feeding** dog | 11.6-17.2, 27-29.4 | adult **touching** dog | 9.1-18.1, 21.2-24, 29.5-31.8, 45.4-51.5 | same | different | same | 0.25 | no |
| adult **caressing** dog | 23-25.8, 29.4-37.2 | adult **caressing** dog | 29.5-34.8 | same | same | same | 0.50 | no |
| dog **biting** toy | 1-2.8, 5.4-7.2, 9.8-11.6, 42-44.4, 45.4-57.2 | dog **playing with** toy | 0-9.1, 18.1-29.8, 41.4-57.2 | same | close | same | 0.46 | no |
| adult **holding** dog | 51.8-57.2 | adult **holding** dog | 51.5-57.2 | same | same | same | 0.95 | yes |

**Right: 1 of 7.** Written but matching no human relation (8): adult in front of wall (0-57.2); adult wearing bag (0-56.6); adult holding toy (0-33.5, 38.9-44.5, 48.4-48.9); dog playing with toy (0-9.1, 18.1-29.8, 41.4-57.2); dog touching adult (0-1.5, 24-29.5, 31.8-34.8, 41.4-45.4); adult touching bag (6.1-12.2, 24-26.2, 47.5-48.4); adult touching dog (9.1-18.1, 21.2-24, 29.5-31.8, 45.4-51.5); adult caressing dog (29.5-34.8)
