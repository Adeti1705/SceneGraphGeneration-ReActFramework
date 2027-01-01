# Video 6e0a6558-c212-4cab-b374-007671edb59c_1 (ego4d, 74.0 s): every step of version 7

**Looks used:** 3 of 4  |  **frames:** 38 of 46  |  **model calls:** 3  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 28.6%, precision 26.7%; exact words: recall 14.3%  |  **version 5 on this video:** lenient recall 7.1%, precision 3.3%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 3 6 44 64 67 73.8
- weak peaks (s): 9 21
- quiet stretches: 23-41 s
- scene cuts (s): 73.8

## Step 2. The code prepares the start

- backbone frames (s): 0, 8.2, 16.4, 24.6, 32.8, 41, 49.2, 57.4, 65.6, 73.8
- budget: 4 looks and 46 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (10):** 0, 8.2, 16.4, 24.6, 32.8, 41, 49.2, 57.4, 65.6, 73.8 s  (reported back: 10; reply parsed: True)

**New entities:** E1 = adult (person wearing black pants and black shoes); E2 = floor (tiled floor); E3 = mop (mop with silver and blue handle); E4 = bucket (white and blue spin mop bucket); E5 = sink (white utility sink with metal rim); E6 = faucet (silver faucet on the sink); E7 = mop (mop with green handle); E8 = door (dark brown door)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 | E1 standing on E2; E3 on E2; E4 on E2 | E1 holding E3; E1 cleaning E2 | - |
| 8.2 | E1 E2 E3 E4 E8 | E1 standing on E2; E4 on E2 | E1 holding E3; E1 walking on E2 | - |
| 16.4 | E1 E2 E4 E5 E6 E7 | E1 standing on E2; E4 on E2; E6 on E5; E7 in E5 | E1 holding E7 | - |
| 24.6 | E1 E2 E4 E5 E6 E7 | E1 standing on E2; E4 on E2; E6 on E5; E7 in E5 | E1 holding E7 | - |
| 32.8 | E1 E2 E4 E5 E6 E7 | E1 standing on E2; E4 on E2; E6 on E5; E7 in E5 | E1 holding E7 | - |
| 41.0 | E1 E2 E4 E5 E7 | E1 standing on E2; E4 on E2; E7 in E5 | E1 holding E7 | - |
| 49.2 | E1 E2 E4 E5 E7 | E1 standing on E2; E4 on E2; E7 in E5 | E1 touching E4 | - |
| 57.4 | E1 E2 E5 E6 E7 | E1 standing on E2; E6 on E5; E7 in E5 | E1 touching E6 | - |
| 65.6 | E1 E2 E8 | E1 standing on E2 | E1 walking on E2 | - |
| 73.8 | E2 E8 | - | - | - |

**Next move:** look: Check strong and weak peaks to bound mopping, rinsing, bucket handling, handwashing, and walking out.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) standing on E2 (floor) | state | 0, 8.2, 16.4, 24.6, 32.8, 41, 49.2, 57.4, 65.6 | 0-69.7 (start/end rough) |
| R2 | E3 (mop) on E2 (floor) | state | 0 | 0-4.1 (start/end rough) |
| R3 | E4 (bucket) on E2 (floor) | state | 0, 8.2, 16.4, 24.6, 32.8, 41, 49.2 | 0-53.3 (start/end rough) |
| R4 | E1 (adult) holding E3 (mop) | action | 0; 8.2 | 0-4.1 (seen once); 4.1-12.3 (seen once) |
| R5 | E1 (adult) cleaning E2 (floor) | action | 0 | 0-4.1 (seen once) |
| R6 | E1 (adult) walking on E2 (floor) | action | 8.2; 65.6 | 4.1-12.3 (seen once); 61.5-69.7 (seen once) |
| R7 | E6 (faucet) on E5 (sink) | state | 16.4, 24.6, 32.8, 57.4 | 12.3-61.5 (start/end rough) |
| R8 | E7 (mop) in E5 (sink) | state | 16.4, 24.6, 32.8, 41, 49.2, 57.4 | 12.3-61.5 (start/end rough) |
| R9 | E1 (adult) holding E7 (mop) | action | 16.4; 24.6; 32.8; 41 | 12.3-32.8 (seen once); 20.5-36.9 (seen once); 28.7-41 (seen once); 36.9-45.1 (seen once) |
| R10 | E1 (adult) touching E4 (bucket) | action | 49.2 | 45.1-53.3 (seen once) |
| R11 | E1 (adult) touching E6 (faucet) | action | 57.4 | 45.1-61.5 (seen once) |

**Still open:** R1 0-65.6 s (start/end rough); R2 0-0 s (start/end rough); R3 0-49.2 s (start/end rough); R4 0-0 s (seen once); R4 8.2-8.2 s (seen once); R5 0-0 s (seen once); R6 8.2-8.2 s (seen once); R6 65.6-65.6 s (seen once); R7 16.4-57.4 s (start/end rough); R8 16.4-57.4 s (start/end rough); R9 16.4-16.4 s (seen once); R9 24.6-24.6 s (seen once); R9 32.8-32.8 s (seen once); R9 41-41 s (seen once); R10 49.2-49.2 s (seen once); R11 57.4-57.4 s (seen once)

**Budget after:** 3 look(s) and 36 frame(s) left

## Look 2 (look)

**Why this look:** Check strong and weak peaks to bound mopping, rinsing, bucket handling, handwashing, and walking out.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 0-10 | 6 | When does E1 stop cleaning E2 with E3 and walk into the utility room? | 0.0-10.0 s, 6 frames |
| B | 14-23 | 5 | When does E1 start holding E7 and put it in E5? | 14.0-23.0 s, 5 frames |
| C | 42-52 | 6 | When does E1 stop holding E7 and touch E4? | 42.0-52.0 s, 6 frames |
| D | 55-69 | 7 | When does E1 wash hands at E6 and walk out? | 55.0-69.0 s, 7 frames |

**Frames shown (24):** 0, 2, 4, 6, 8, 10, 14, 16.2, 18.4, 20.8, 23, 42, 44, 46, 48, 50, 52, 55, 57.4, 59.6, 62, 64.4, 66.6, 69 s  (reported back: 24; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 | E1 standing on E2; E3 on E2; E4 on E2 | E1 holding E3; E1 cleaning E2 | - |
| 2.0 | E1 E2 E3 E4 E8 | E1 standing on E2; E3 on E2; E4 on E2 | E1 holding E3; E1 cleaning E2 | - |
| 4.0 | E1 E2 E4 E8 | E1 standing on E2; E4 on E2 | E1 walking on E2 | - |
| 6.0 | E1 E2 E4 E8 | E1 standing on E2; E4 on E2 | E1 walking on E2 | - |
| 8.0 | E1 E2 E3 E4 E8 | E1 standing on E2; E4 on E2 | E1 holding E3; E1 walking on E2 | - |
| 10.0 | E1 E2 E4 E5 E6 E7 E8 | E1 standing on E2; E6 on E5; E7 in E5 | E1 holding E4; E1 walking on E2 | - |
| 14.0 | E1 E2 E4 E5 E6 E7 | E1 standing on E2; E6 on E5; E7 in E5 | E1 holding E4 | - |
| 16.2 | E1 E2 E4 E5 E6 E7 | E1 standing on E2; E4 on E2; E6 on E5; E7 in E5 | E1 holding E7 | - |
| 18.4 | E1 E2 E4 E5 E6 E7 | E1 standing on E2; E4 on E2; E6 on E5; E7 in E5 | E1 holding E7; E1 touching E4 | - |
| 20.8 | E1 E2 E4 E5 E6 E7 | E1 standing on E2; E4 on E2; E6 on E5; E7 in E5 | E1 holding E7; E1 touching E6 | - |
| 23.0 | E1 E2 E5 E6 E7 | E1 standing on E2; E6 on E5; E7 in E5 | E1 holding E7 | - |
| 42.0 | E1 E2 E4 E5 E6 E7 | E1 standing on E2; E4 on E2; E6 on E5; E7 in E5 | E1 holding E7 | - |
| 44.0 | E1 E2 E4 E8 | E1 standing on E2; E4 on E2 | E1 walking on E2 | - |
| 46.0 | E1 E2 E3 E4 E8 | E1 standing on E2; E3 on E2; E4 on E2 | E1 holding E3; E1 walking on E2 | - |
| 48.0 | E1 E2 E3 E4 E5 E6 E7 E8 | E1 standing on E2; E3 on E2; E4 on E2; E6 on E5; E7 in E5 | E1 holding E3; E1 walking on E2 | - |
| 50.0 | E1 E2 E3 E4 E5 E7 | E1 standing on E2; E3 on E2; E4 on E2; E7 in E5 | E1 touching E4 | - |
| 52.0 | E1 E2 E3 E4 E5 E6 E7 E8 | E1 standing on E2; E4 on E2; E6 on E5; E7 in E5 | E1 holding E3 | - |
| 55.0 | E1 E2 E3 E4 E5 E6 E7 | E1 standing on E2; E3 in E4; E4 on E2; E6 on E5; E7 in E5 | E1 touching E6 | - |
| 57.4 | E1 E2 E5 E6 E7 | E1 standing on E2; E6 on E5; E7 in E5 | E1 touching E6 | - |
| 59.6 | E1 E2 E5 E6 E7 | E1 standing on E2; E6 on E5; E7 in E5 | E1 touching E6 | - |
| 62.0 | E1 E2 E5 E6 E7 | E1 standing on E2; E6 on E5; E7 in E5 | E1 touching E6 | - |
| 64.4 | E1 E2 E5 E6 E7 E8 | E1 standing on E2; E6 on E5; E7 in E5 | - | - |
| 66.6 | E1 E2 E8 | E1 standing on E2 | E1 walking on E2 | - |
| 69.0 | E1 E2 E8 | E1 standing on E2 | E1 walking on E2 | - |

**Next move:** look: Check the end of the video (69-74 s) around the 73.8 s scene cut to close R1 and R6.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) standing on E2 (floor) | state | 0, 2, 4, 6, 8, 8.2, 10, 14, 16.2, 16.4, 18.4, 20.8, 23, 24.6, 32.8, 41, 42, 44, 46, 48, 49.2, 50, 52, 55, 57.4, 59.6, 62, 64.4, 65.6, 66.6, 69 | 0-71.4 (start/end rough) |
| R2 | E3 (mop) on E2 (floor) | state | 0, 2; 46, 48, 50 | 0-5 (start/end rough); 27.1-51 (start/end rough) |
| R3 | E4 (bucket) on E2 (floor) | state | 0, 2, 4, 6, 8, 8.2; 16.2, 16.4, 18.4, 20.8, 24.6, 32.8, 41, 42, 44, 46, 48, 49.2, 50, 52, 55 | 0-9.1 (confirmed); 15.1-56.2 (start/end rough) |
| R4 | E1 (adult) holding E3 (mop) | action | 0, 2; 8, 8.2; 46, 48; 52 | 0-26 (start/end rough); 7-29.1 (start/end rough); 45-49 (confirmed); 51-53.5 (seen once) |
| R5 | E1 (adult) cleaning E2 (floor) | action | 0, 2 | 0-3 (confirmed) |
| R6 | E1 (adult) walking on E2 (floor) | action | 4, 6, 8, 8.2, 10; 44, 46, 48; 65.6, 66.6, 69 | 3-12 (start/end rough); 43-48.6 (confirmed); 65-71.4 (start/end rough) |
| R7 | E6 (faucet) on E5 (sink) | state | 10, 14, 16.2, 16.4, 18.4, 20.8, 23, 24.6, 32.8, 42, 48, 52, 55, 57.4, 59.6, 62, 64.4 | 9.1-65 (confirmed) |
| R8 | E7 (mop) in E5 (sink) | state | 10, 14, 16.2, 16.4, 18.4, 20.8, 23, 24.6, 32.8, 41, 42, 48, 49.2, 50, 52, 55, 57.4, 59.6, 62, 64.4 | 9.1-65 (confirmed) |
| R9 | E1 (adult) holding E7 (mop) | action | 16.2, 16.4, 18.4, 20.8, 23, 24.6; 32.8; 41, 42 | 15.1-36.3 (start/end rough); 23.4-40.4 (seen once); 27.5-45 (start/end rough) |
| R10 | E1 (adult) touching E4 (bucket) | action | 18.4; 49.2, 50 | 17.4-19.6 (seen once); 48.6-51 (confirmed) |
| R11 | E1 (adult) touching E6 (faucet) | action | 20.8; 55, 57.4, 59.6, 62 | 19.6-21.9 (seen once); 53.5-63.2 (start/end rough) |
| R12 | E1 (adult) holding E4 (bucket) | action | 10; 14 | 9.1-13.1 (seen once); 11.1-15.1 (seen once) |
| R13 | E3 (mop) in E4 (bucket) | state | 55 | 53.5-56.2 (start/end rough) |

**Still open:** R1 0-69 s (start/end rough); R2 0-2 s (start/end rough); R2 46-50 s (start/end rough); R3 16.2-55 s (start/end rough); R4 0-2 s (start/end rough); R4 8-8.2 s (start/end rough); R4 52-52 s (seen once); R6 4-10 s (start/end rough); R6 65.6-69 s (start/end rough); R9 16.2-24.6 s (start/end rough); R9 32.8-32.8 s (seen once); R9 41-42 s (start/end rough); R10 18.4-18.4 s (seen once); R11 20.8-20.8 s (seen once); R11 55-62 s (start/end rough); R12 10-10 s (seen once); R12 14-14 s (seen once); R13 55-55 s (start/end rough)

**Budget after:** 2 look(s) and 12 frame(s) left

## Look 3 (look)

**Why this look:** Check the end of the video (69-74 s) around the 73.8 s scene cut to close R1 and R6.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 69-73.8 | 4 | Does E1 keep walking on E2 until the end of the video? | 69.0-74.0 s, 4 frames |

**Frames shown (4):** 69, 70.6, 72.2, 73.8 s  (reported back: 4; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 69.0 | E1 E2 E8 | E1 standing on E2 | E1 walking on E2 | - |
| 70.6 | E1 E2 E8 | E1 standing on E2 | E1 touching E8; E1 opening E8 | - |
| 72.2 | E2 E8 | - | - | - |
| 73.8 | E2 E8 | - | - | - |

**Accepted without looking again:** R10: brief touch on bucket at 18.4 s; R11: brief touch on faucet at 20.8 s; R12: brief holds on bucket at 10 s and 14 s

**Next move:** answer: We have covered the end of the video (E1 walks on E2, opens E8 at 70.6 s, and exits) and resolved the main timeline.

**Notebook after look 3:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (adult) standing on E2 (floor) | state | 0, 2, 4, 6, 8, 8.2, 10, 14, 16.2, 16.4, 18.4, 20.8, 23, 24.6, 32.8, 41, 42, 44, 46, 48, 49.2, 50, 52, 55, 57.4, 59.6, 62, 64.4, 65.6, 66.6, 69, 70.6 | 0-71.4 (confirmed) |
| R2 | E3 (mop) on E2 (floor) | state | 0, 2; 46, 48, 50 | 0-5 (start/end rough); 27.1-51 (start/end rough) |
| R3 | E4 (bucket) on E2 (floor) | state | 0, 2, 4, 6, 8, 8.2; 16.2, 16.4, 18.4, 20.8, 24.6, 32.8, 41, 42, 44, 46, 48, 49.2, 50, 52, 55 | 0-9.1 (confirmed); 15.1-56.2 (start/end rough) |
| R4 | E1 (adult) holding E3 (mop) | action | 0, 2; 8, 8.2; 46, 48; 52 | 0-26 (start/end rough); 7-29.1 (start/end rough); 45-49 (confirmed); 51-53.5 (seen once) |
| R5 | E1 (adult) cleaning E2 (floor) | action | 0, 2 | 0-3 (confirmed) |
| R6 | E1 (adult) walking on E2 (floor) | action | 4, 6, 8, 8.2, 10; 44, 46, 48; 65.6, 66.6, 69 | 3-12 (start/end rough); 43-48.6 (confirmed); 65-69.8 (confirmed) |
| R7 | E6 (faucet) on E5 (sink) | state | 10, 14, 16.2, 16.4, 18.4, 20.8, 23, 24.6, 32.8, 42, 48, 52, 55, 57.4, 59.6, 62, 64.4 | 9.1-65 (confirmed) |
| R8 | E7 (mop) in E5 (sink) | state | 10, 14, 16.2, 16.4, 18.4, 20.8, 23, 24.6, 32.8, 41, 42, 48, 49.2, 50, 52, 55, 57.4, 59.6, 62, 64.4 | 9.1-65 (confirmed) |
| R9 | E1 (adult) holding E7 (mop) | action | 16.2, 16.4, 18.4, 20.8, 23, 24.6; 32.8; 41, 42 | 15.1-36.3 (start/end rough); 23.4-40.4 (seen once); 27.5-45 (start/end rough) |
| R10 | E1 (adult) touching E4 (bucket) | action | 18.4; 49.2, 50 | 17.4-19.6 (seen once); 48.6-51 (confirmed) ACCEPTED: brief touch on bucket at 18.4 s |
| R11 | E1 (adult) touching E6 (faucet) | action | 20.8; 55, 57.4, 59.6, 62 | 19.6-21.9 (seen once); 53.5-63.2 (start/end rough) ACCEPTED: brief touch on faucet at 20.8 s |
| R12 | E1 (adult) holding E4 (bucket) | action | 10; 14 | 9.1-13.1 (seen once); 11.1-15.1 (seen once) ACCEPTED: brief holds on bucket at 10 s and 14 s |
| R13 | E3 (mop) in E4 (bucket) | state | 55 | 53.5-56.2 (start/end rough) |
| R14 | E1 (adult) touching E8 (door) | action | 70.6 | 69.8-71.4 (seen once) |
| R15 | E1 (adult) opening E8 (door) | action | 70.6 | 69.8-71.4 (seen once) |

**Still open:** R2 0-2 s (start/end rough); R2 46-50 s (start/end rough); R3 16.2-55 s (start/end rough); R4 0-2 s (start/end rough); R4 8-8.2 s (start/end rough); R4 52-52 s (seen once); R6 4-10 s (start/end rough); R9 16.2-24.6 s (start/end rough); R9 32.8-32.8 s (seen once); R9 41-42 s (start/end rough); R13 55-55 s (start/end rough); R14 70.6-70.6 s (seen once); R15 70.6-70.6 s (seen once)

**Budget after:** 1 look(s) and 8 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| adult **standing on** floor | 0-71.4 |
| mop **on** floor | 0-5, 27.1-51 |
| bucket **on** floor | 0-9.1, 15.1-56.2 |
| adult **holding** mop | 0-29.1, 45-49, 51-53.5 |
| adult **cleaning** floor | 0-3 |
| adult **walking on** floor | 3-12, 43-48.6, 65-69.8 |
| faucet **on** sink | 9.1-65 |
| mop **in** sink | 9.1-65 |
| adult **holding** mop | 15.1-45 |
| adult **touching** bucket | 17.4-19.6, 48.6-51 |
| adult **touching** faucet | 19.6-21.9, 53.5-63.2 |
| adult **holding** bucket | 9.1-15.1 |
| mop **in** bucket | 53.5-56.2 |
| adult **touching** door | 69.8-71.4 |
| adult **opening** door | 69.8-71.4 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| bucket **on** floor | 0-5.4 | bucket **on** floor | 0-9.1, 15.1-56.2 | same | same | same | 0.11 | no |
| adult **holding** bucket | 4.8-20, 49-51 | adult **holding** bucket | 9.1-15.1 | same | same | same | 0.35 | no |
| adult **holding** mop | 0-9.8, 45.2-54.2 | adult **holding** mop | 0-29.1, 45-49, 51-53.5, 15.1-45 | same | same | same | 0.30 | no |
| adult **walking on** floor | 2-11.6, 43.2-45.2, 46.4-49, 66.6-70 | adult **walking on** floor | 3-12, 43-48.6, 65-69.8 | same | same | same | 0.76 | yes |
| adult **pouring** bucket | 11.6-15 | adult **holding** bucket | 9.1-15.1 | same | close | same | 0.57 | yes |
| adult **holding** mop | 15-42.8 | adult **holding** mop | 0-29.1, 45-49, 51-53.5, 15.1-45 | same | same | same | 0.54 | yes |
| adult **opening** faucet | 20.6-21.6, 54.2-55.2 | adult **touching** faucet | 19.6-21.9, 53.5-63.2 | same | close | same | 0.17 | no |
| adult **holding** bag | 22.2-24.2 | adult **touching** bucket | 17.4-19.6, 48.6-51 | same | close | close | 0.00 | no |
| adult **cleaning** mop | 24.2-35 | adult **holding** mop | 0-29.1, 45-49, 51-53.5, 15.1-45 | same | different | same | 0.21 | no |
| adult **touching** faucet | 34.8-36 | adult **touching** faucet | 19.6-21.9, 53.5-63.2 | same | same | same | 0.00 | no |
| adult **closing** faucet | 36.6-38.2, 62-63.4 | adult **touching** faucet | 19.6-21.9, 53.5-63.2 | same | close | same | 0.09 | no |
| adult **touching** wall | 66.8-68.2 | adult **walking on** floor | 3-12, 43-48.6, 65-69.8 | same | close | close | 0.07 | no |
| adult **closing** door | 70-72 | adult **touching** door | 69.8-71.4 | same | close | same | 0.64 | yes |
| adult **standing on** floor | 72-73 | adult **standing on** floor | 0-71.4 | same | same | same | 0.00 | no |

**Right: 4 of 14.** Written but matching no human relation (10): adult standing on floor (0-71.4); mop on floor (0-5, 27.1-51); bucket on floor (0-9.1, 15.1-56.2); adult cleaning floor (0-3); faucet on sink (9.1-65); mop in sink (9.1-65); adult touching bucket (17.4-19.6, 48.6-51); adult touching faucet (19.6-21.9, 53.5-63.2); mop in bucket (53.5-56.2); adult opening door (69.8-71.4)
