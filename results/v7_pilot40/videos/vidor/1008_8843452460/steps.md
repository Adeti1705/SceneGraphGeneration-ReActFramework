# Video 1008_8843452460 (vidor, 37.6 s): every step of version 7

**Looks used:** 2 of 4  |  **frames:** 25 of 32  |  **model calls:** 2  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 40.0%, precision 28.6%; exact words: recall 30.0%  |  **version 5 on this video:** lenient recall 40.0%, precision 19.0%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 2 8 30
- weak peaks (s): 27
- quiet stretches: 14-25 s
- scene cuts (s): 3 8 9 30 31 32

## Step 2. The code prepares the start

- backbone frames (s): 0, 7.48, 14.96, 22.44, 29.92, 37.4
- budget: 4 looks and 32 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (6):** 0, 7.4, 15, 22.4, 30, 37.4 s  (reported back: 6; reply parsed: True)

**New entities:** E1 = adult (woman in a green shirt and grey shorts); E2 = baby (baby in a light yellow outfit); E3 = ball (green striped watermelon-patterned ball); E4 = bed (bed with green and yellow striped sheet); E5 = toy (blue and white plush stick toy)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4 | E1 holding E3; E1 looking at E2 | - |
| 7.4 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4; E3 on E4 | E1 looking at E2 | - |
| 15.0 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4; E3 on E4 | - | - |
| 22.4 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4; E3 on E4 | - | - |
| 30.0 | E1 E2 E4 E5 | E1 sitting on E4; E2 lying on E4 | E1 holding E5 | - |
| 37.4 | E1 E2 E4 E5 | E1 sitting on E4; E2 lying on E4; E5 on E4 | E1 touching E5 | - |

**Next move:** look: Check the strong peaks and scene cuts to bound E1 holding E3, E1 holding E5, and any actions around 8s.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) sitting on E4 (bed) | state | 0, 7.4, 15, 22.4, 30, 37.4 | 0-37.6 (confirmed) |
| R2 | E2 (baby) lying on E4 (bed) | state | 0, 7.4, 15, 22.4, 30, 37.4 | 0-37.6 (confirmed) |
| R3 | E1 (adult) holding E3 (ball) | action | 0 | 0-3.7 (seen once) |
| R4 | E1 (adult) looking at E2 (baby) | action | 0; 7.4 | 0-7.5 (seen once); 3.7-11.2 (seen once) |
| R5 | E3 (ball) on E4 (bed) | state | 7.4, 15, 22.4 | 3.7-26.2 (start/end rough) |
| R6 | E1 (adult) holding E5 (toy) | action | 30 | 26.2-33.7 (seen once) |
| R7 | E5 (toy) on E4 (bed) | state | 37.4 | 33.7-37.6 (start/end rough) |
| R8 | E1 (adult) touching E5 (toy) | action | 37.4 | 33.7-37.6 (seen once) |

**Still open:** R3 0-0 s (seen once); R4 0-0 s (seen once); R4 7.4-7.4 s (seen once); R5 7.4-22.4 s (start/end rough); R6 30-30 s (seen once); R7 37.4-37.4 s (start/end rough); R8 37.4-37.4 s (seen once)

**Budget after:** 3 look(s) and 26 frame(s) left

## Look 2 (look)

**Why this look:** Check the strong peaks and scene cuts to bound E1 holding E3, E1 holding E5, and any actions around 8s.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 0.5-5 | 6 | When does E1 stop holding E3? | 0.5-5.0 s, 6 frames |
| B | 7-11.5 | 6 | What actions happen around 8-9s? | 7.0-11.5 s, 6 frames |
| C | 26.5-32.5 | 7 | When does E1 start holding E5? | 26.5-32.5 s, 7 frames |

**Frames shown (19):** 0.4, 1.4, 2.4, 3.2, 4, 5, 7, 8, 8.8, 9.6, 10.6, 11.6, 26.4, 27.6, 28.4, 29.6, 30.4, 31.6, 32.4 s  (reported back: 19; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.4 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4 | E1 holding E3; E1 looking at E2 | - |
| 1.4 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4 | E1 throwing E3; E1 looking at E3 | - |
| 2.4 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4 | E1 holding E3; E1 looking at E3 | - |
| 3.2 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4 | E1 holding E3; E2 touching E3; E1 looking at E2 | - |
| 4.0 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4 | E1 touching E3; E2 holding E3; E1 looking at E2 | - |
| 5.0 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4 | E1 holding E3; E2 touching E3; E1 looking at E2 | - |
| 7.0 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4; E3 on E4 | E1 looking at E2 | - |
| 8.0 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4; E3 on E4 | - | E1 looking at E2 |
| 8.8 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4; E3 on E4 | E2 looking at E3 | E1 looking at E2 |
| 9.6 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4; E3 on E4 | - | E1 looking at E2 |
| 10.6 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4; E3 on E4 | - | E1 looking at E2 |
| 11.6 | E1 E2 E3 E4 | E1 sitting on E4; E2 lying on E4; E3 on E4 | E2 looking at E3 | E1 looking at E2 |
| 26.4 | E1 E2 E3 E4 E5 | E1 sitting on E4; E2 lying on E4; E3 on E4 | E1 holding E5 | E1 looking at E2 |
| 27.6 | E1 E2 E3 E4 E5 | E1 sitting on E4; E2 lying on E4; E3 on E4; E5 on E4 | E1 touching E3; E2 looking at E3 | E1 looking at E2 |
| 28.4 | E1 E2 E4 E5 | E1 sitting on E4; E2 lying on E4 | E1 holding E5 | E1 looking at E2 |
| 29.6 | E1 E2 E4 E5 | E1 sitting on E4; E2 lying on E4 | E1 holding E5 | E1 looking at E2 |
| 30.4 | E1 E2 E4 E5 | E1 sitting on E4; E2 lying on E4 | E1 holding E5 | E1 looking at E2 |
| 31.6 | E1 E2 E4 E5 | E1 sitting on E4; E2 lying on E4 | E1 holding E5 | E1 looking at E2 |
| 32.4 | E1 E2 E4 E5 | E1 sitting on E4; E2 lying on E4 | E1 holding E5 | E1 looking at E2 |

**Accepted without looking again:** R8: A brief touch at the end of the video; one frame is enough.

**Next move:** answer: All major states and actions have been localized and confirmed.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) sitting on E4 (bed) | state | 0, 0.4, 1.4, 2.4, 3.2, 4, 5, 7, 7.4, 8, 8.8, 9.6, 10.6, 11.6, 15, 22.4, 26.4, 27.6, 28.4, 29.6, 30, 30.4, 31.6, 32.4, 37.4 | 0-37.6 (confirmed) |
| R2 | E2 (baby) lying on E4 (bed) | state | 0, 0.4, 1.4, 2.4, 3.2, 4, 5, 7, 7.4, 8, 8.8, 9.6, 10.6, 11.6, 15, 22.4, 26.4, 27.6, 28.4, 29.6, 30, 30.4, 31.6, 32.4, 37.4 | 0-37.6 (confirmed) |
| R3 | E1 (adult) holding E3 (ball) | action | 0, 0.4; 2.4, 3.2; 5 | 0-0.9 (confirmed); 1.9-3.6 (confirmed); 4.5-6 (seen once) |
| R4 | E1 (adult) looking at E2 (baby) | action | 0, 0.4; 3.2, 4, 5, 7, 7.4 | 0-0.9 (confirmed); 2.8-11.2 (start/end rough) |
| R5 | E3 (ball) on E4 (bed) | state | 7, 7.4, 8, 8.8, 9.6, 10.6, 11.6, 15, 22.4, 26.4, 27.6 | 6-28 (confirmed) |
| R6 | E1 (adult) holding E5 (toy) | action | 26.4; 28.4, 29.6, 30, 30.4, 31.6, 32.4 | 24.4-27 (seen once); 28-34.9 (start/end rough) |
| R7 | E5 (toy) on E4 (bed) | state | 27.6; 37.4 | 27-28 (confirmed); 34.9-37.6 (start/end rough) |
| R8 | E1 (adult) touching E5 (toy) | action | 37.4 | 34.9-37.6 (seen once) ACCEPTED: A brief touch at the end of the video; one frame is enough. |
| R9 | E1 (adult) throwing E3 (ball) | action | 1.4 | 0.9-1.9 (seen once) |
| R10 | E1 (adult) looking at E3 (ball) | action | 1.4, 2.4 | 0.9-2.8 (confirmed) |
| R11 | E2 (baby) touching E3 (ball) | action | 3.2; 5 | 2.8-3.6 (seen once); 4.5-6 (seen once) |
| R12 | E1 (adult) touching E3 (ball) | action | 4; 27.6 | 3.6-4.5 (seen once); 27-28 (seen once) |
| R13 | E2 (baby) holding E3 (ball) | action | 4 | 3.6-4.5 (seen once) |
| R14 | E2 (baby) looking at E3 (ball) | action | 8.8; 11.6; 27.6 | 8.4-9.2 (seen once); 11.1-13.3 (seen once); 27-28 (seen once) |

**Still open:** R3 5-5 s (seen once); R4 3.2-7.4 s (start/end rough); R6 26.4-26.4 s (seen once); R6 28.4-32.4 s (start/end rough); R7 37.4-37.4 s (start/end rough); R9 1.4-1.4 s (seen once); R11 3.2-3.2 s (seen once); R11 5-5 s (seen once); R12 4-4 s (seen once); R12 27.6-27.6 s (seen once); R13 4-4 s (seen once); R14 8.8-8.8 s (seen once); R14 11.6-11.6 s (seen once); R14 27.6-27.6 s (seen once)

**Budget after:** 2 look(s) and 7 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| adult **sitting on** bed | 0-37.6 |
| baby **lying on** bed | 0-37.6 |
| adult **holding** ball | 0-6 |
| adult **looking at** baby | 0-0.9, 2.8-11.2 |
| ball **on** bed | 6-28 |
| adult **holding** toy | 24.4-34.9 |
| toy **on** bed | 27-28, 34.9-37.6 |
| adult **touching** toy | 34.9-37.6 |
| adult **throwing** ball | 0.9-1.9 |
| adult **looking at** ball | 0.9-2.8 |
| baby **touching** ball | 2.8-6 |
| adult **touching** ball | 3.6-4.5, 27-28 |
| baby **holding** ball | 3.6-4.5 |
| baby **looking at** ball | 8.4-9.2, 11.1-13.3, 27-28 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| adult **holding** ball | 0-1.2, 2-6.4 | adult **holding** ball | 0-6 | same | same | same | 0.81 | yes |
| adult **throwing** ball | 1.2-2 | adult **throwing** ball | 0.9-1.9 | same | same | same | 0.64 | yes |
| pillow **on** bed | 0-37.6 | (nothing close) |  |  |  |  |  | no |
| child **holding** ball | 16.2-29 | adult **holding** toy | 24.4-34.9 | close | same | close | 0.25 | no |
| ball **on** bed | 35-134 | toy **on** bed | 27-28, 34.9-37.6 | close | same | same | 0.03 | no |
| adult **holding** toy | 22.8-27.6, 29.4-31.6 | adult **holding** toy | 24.4-34.9 | same | same | same | 0.45 | no |
| toy **touching** ball | 25.8-26.2 | ball **on** bed | 6-28 | close | close | different | 0.02 | no |
| adult **sitting on** bed | 0-37.6 | adult **sitting on** bed | 0-37.6 | same | same | same | 1.00 | yes |
| child **lying on** bed | 0-37.6 | adult **sitting on** bed | 0-37.6 | close | close | same | 1.00 | yes |
| pillow **on** bed | 0-37.6 | (nothing close) |  |  |  |  |  | no |

**Right: 4 of 10.** Written but matching no human relation (11): baby lying on bed (0-37.6); adult looking at baby (0-0.9, 2.8-11.2); ball on bed (6-28); adult holding toy (24.4-34.9); toy on bed (27-28, 34.9-37.6); adult touching toy (34.9-37.6); adult looking at ball (0.9-2.8); baby touching ball (2.8-6); adult touching ball (3.6-4.5, 27-28); baby holding ball (3.6-4.5); baby looking at ball (8.4-9.2, 11.1-13.3, 27-28)
