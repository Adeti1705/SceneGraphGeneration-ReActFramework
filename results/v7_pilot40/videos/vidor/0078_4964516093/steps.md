# Video 0078_4964516093 (vidor, 54.8 s): every step of version 7

**Looks used:** 2 of 4  |  **frames:** 23 of 38  |  **model calls:** 2  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 62.5%, precision 31.2%; exact words: recall 62.5%  |  **version 5 on this video:** lenient recall 37.5%, precision 13.0%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 1 4 8 12 35 37 44
- weak peaks (s): 29
- quiet stretches: none
- scene cuts (s): 35

## Step 2. The code prepares the start

- backbone frames (s): 0, 7.8, 15.6, 23.4, 31.2, 39, 46.8, 54.6
- budget: 4 looks and 38 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (8):** 0, 7.8, 15.6, 23.4, 31.2, 39, 46.8, 54.6 s  (reported back: 8; reply parsed: True)

**New entities:** E1 = child (child in a black outfit); E2 = child (child in a white dress); E3 = hat (black top hat); E4 = cloth (white veil); E5 = carpet (brown patterned carpet on wooden floor); E6 = fan (white standing fan)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 | E1 wearing E3; E2 wearing E4; E1 next to E2 | E2 hugging E1; E1 hugging E2 | - |
| 7.8 | E1 E2 E3 E4 | E1 wearing E3; E2 wearing E4; E1 next to E2 | E2 hugging E1; E1 hugging E2 | - |
| 15.6 | E1 E2 E3 E4 | E1 wearing E3; E2 wearing E4; E1 next to E2 | E2 hugging E1; E1 hugging E2 | - |
| 23.4 | E1 E2 E3 E4 E5 E6 | E1 wearing E3; E2 wearing E4; E1 next to E2; E6 on E5 | E1 hugging E2; E2 hugging E1 | - |
| 31.2 | E1 E2 E3 E4 | E1 wearing E3; E2 wearing E4; E1 next to E2 | E2 hugging E1 | - |
| 39.0 | E1 E2 E4 E6 | E2 wearing E4; E1 next to E2 | E1 touching E2 | - |
| 46.8 | E1 E2 E4 E5 E6 | E1 lying on E5; E2 lying on E5; E2 wearing E4; E6 on E5 | E1 touching E4 | - |
| 54.6 | E1 E2 E3 E4 E5 E6 | E6 on E5; E1 next to E2 | E2 holding E4; E1 holding E3 | - |

**Next move:** look: Check the scene cut and strong peaks at 35s, 37s, and 44s, and see when E1 and E2 stop hugging, lie on the carpet, and hold the hat and veil.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (child) wearing E3 (hat) | state | 0, 7.8, 15.6, 23.4, 31.2 | 0-42.9 (start/end rough) |
| R2 | E2 (child) wearing E4 (cloth) | state | 0, 7.8, 15.6, 23.4, 31.2, 39, 46.8 | 0-50.7 (start/end rough) |
| R3 | E1 (child) next to E2 (child) | state | 0, 7.8, 15.6, 23.4, 31.2, 39; 54.6 | 0-42.9 (start/end rough); 50.7-54.8 (start/end rough) |
| R4 | E2 (child) hugging E1 (child) | action | 0; 7.8; 15.6; 23.4; 31.2 | 0-19.5 (seen once); 3.9-23.4 (seen once); 11.7-27.3 (seen once); 19.5-31.2 (seen once); 27.3-35.1 (seen once) |
| R5 | E1 (child) hugging E2 (child) | action | 0; 7.8; 15.6; 23.4 | 0-15.6 (seen once); 3.9-19.5 (seen once); 11.7-23.4 (seen once); 19.5-27.3 (seen once) |
| R6 | E6 (fan) on E5 (carpet) | state | 23.4, 46.8, 54.6 | 19.5-54.8 (start/end rough) |
| R7 | E1 (child) touching E2 (child) | action | 39 | 35.1-42.9 (seen once) |
| R8 | E1 (child) lying on E5 (carpet) | state | 46.8 | 35.1-50.7 (start/end rough) |
| R9 | E2 (child) lying on E5 (carpet) | state | 46.8 | 35.1-50.7 (start/end rough) |
| R10 | E1 (child) touching E4 (cloth) | action | 46.8 | 42.9-50.7 (seen once) |
| R11 | E2 (child) holding E4 (cloth) | action | 54.6 | 50.7-54.8 (seen once) |
| R12 | E1 (child) holding E3 (hat) | action | 54.6 | 42.9-54.8 (seen once) |

**Still open:** R1 0-31.2 s (start/end rough); R2 0-46.8 s (start/end rough); R3 0-39 s (start/end rough); R3 54.6-54.6 s (start/end rough); R4 0-0 s (seen once); R4 7.8-7.8 s (seen once); R4 15.6-15.6 s (seen once); R4 23.4-23.4 s (seen once); R4 31.2-31.2 s (seen once); R5 0-0 s (seen once); R5 7.8-7.8 s (seen once); R5 15.6-15.6 s (seen once); R5 23.4-23.4 s (seen once); R6 23.4-54.6 s (start/end rough); R7 39-39 s (seen once); R8 46.8-46.8 s (start/end rough); R9 46.8-46.8 s (start/end rough); R10 46.8-46.8 s (seen once); R11 54.6-54.6 s (seen once); R12 54.6-54.6 s (seen once)

**Budget after:** 3 look(s) and 30 frame(s) left

## Look 2 (look)

**Why this look:** Check the scene cut and strong peaks at 35s, 37s, and 44s, and see when E1 and E2 stop hugging, lie on the carpet, and hold the hat and veil.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 33-39 | 5 | When do E1 and E2 stop hugging and what happens around the 35s cut? | 33.0-39.0 s, 5 frames |
| B | 42-47 | 5 | When do E1 and E2 lie down on E5? | 42.0-47.0 s, 5 frames |
| C | 48-54 | 5 | When do E1 and E2 get up and start holding E3 and E4? | 48.0-54.0 s, 5 frames |

**Frames shown (15):** 33, 34.4, 36, 37.6, 39, 42, 43.2, 44.4, 45.8, 47, 48, 49.6, 51, 52.4, 54 s  (reported back: 15; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 33.0 | E1 E2 E3 E4 | E1 wearing E3; E2 wearing E4; E1 next to E2 | - | - |
| 34.4 | E1 E2 E3 E4 | E1 wearing E3; E2 wearing E4; E1 next to E2 | - | - |
| 36.0 | E2 E4 E6 | E2 wearing E4 | - | - |
| 37.6 | E2 E4 E5 | E2 wearing E4 | - | - |
| 39.0 | E1 E2 E4 E5 E6 | E2 wearing E4; E1 next to E2 | E1 touching E2 | - |
| 42.0 | E1 E2 E3 E4 E6 | E1 wearing E3; E2 wearing E4; E1 next to E2 | E1 hugging E2; E2 hugging E1 | - |
| 43.2 | E1 E2 E3 E4 E5 E6 | E1 wearing E3; E2 wearing E4; E1 next to E2 | E1 hugging E2; E2 hugging E1 | - |
| 44.4 | E1 E2 E3 E4 E5 E6 | E1 lying on E5; E2 lying on E5; E1 next to E2; E3 on E5 | - | E2 wearing E4 |
| 45.8 | E1 E2 E3 E4 E5 E6 | E1 lying on E5; E2 lying on E5; E1 next to E2; E3 on E5; E2 wearing E4 | - | - |
| 47.0 | E1 E2 E3 E4 E5 E6 | E1 lying on E5; E2 lying on E5; E1 next to E2; E3 on E5; E2 wearing E4 | - | - |
| 48.0 | E1 E2 E4 E5 E6 | E1 lying on E5; E2 lying on E5; E1 next to E2; E2 wearing E4 | - | - |
| 49.6 | E1 E2 E3 E4 E5 E6 | E1 sitting on E5; E2 sitting on E5; E1 next to E2; E2 wearing E4 | E1 holding E3 | - |
| 51.0 | E1 E2 E4 E5 E6 | E1 sitting on E5; E2 sitting on E5; E1 next to E2; E2 wearing E4 | E1 touching E4 | - |
| 52.4 | E1 E2 E3 E4 E5 E6 | E1 next to E2 | E1 holding E3; E2 holding E4 | - |
| 54.0 | E1 E2 E3 E4 E5 E6 | E4 on E6 | E1 holding E3 | - |

**Accepted without looking again:** R4: hugging bouts at 0-31.2s are already captured as separate short moments; R5: hugging bouts at 0-23.4s are already captured as separate short moments; R7: brief touch at 39s; R10: brief touch at 46.8s

**Next move:** answer: All key states and actions across the video, including the 35s cut, hugging, lying down on the carpet, getting up, and holding the hat and veil, have been observed and bounded.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (child) wearing E3 (hat) | state | 0, 7.8, 15.6, 23.4, 31.2, 33, 34.4, 42, 43.2 | 0-43.8 (confirmed) |
| R2 | E2 (child) wearing E4 (cloth) | state | 0, 7.8, 15.6, 23.4, 31.2, 33, 34.4, 36, 37.6, 39, 42, 43.2, 45.8, 46.8, 47, 48, 49.6, 51 | 0-51.7 (confirmed) |
| R3 | E1 (child) next to E2 (child) | state | 0, 7.8, 15.6, 23.4, 31.2, 33, 34.4, 39, 42, 43.2, 44.4, 45.8; 47, 48, 49.6, 51, 52.4; 54.6 | 0-46.3 (confirmed); 46.9-53.2 (confirmed); 54.3-54.8 (confirmed) |
| R4 | E2 (child) hugging E1 (child) | action | 0; 7.8; 15.6; 23.4; 31.2; 42, 43.2 | 0-16.5 (seen once); 3.9-20.4 (seen once); 11.7-24.3 (seen once); 19.5-28.2 (seen once); 27.3-32.1 (seen once); 40.5-43.8 (start/end rough) ACCEPTED: hugging bouts at 0-31.2s are already captured as separate short moments |
| R5 | E1 (child) hugging E2 (child) | action | 0; 7.8; 15.6; 23.4; 42, 43.2 | 0-15.6 (seen once); 3.9-19.5 (seen once); 11.7-23.4 (seen once); 19.5-27.3 (seen once); 40.5-43.8 (start/end rough) ACCEPTED: hugging bouts at 0-23.4s are already captured as separate short moments |
| R6 | E6 (fan) on E5 (carpet) | state | 23.4; 46.8; 54.6 | 19.5-33.3 (start/end rough); 46.3-46.9 (confirmed); 54.3-54.8 (confirmed) |
| R7 | E1 (child) touching E2 (child) | action | 39 | 36.7-40.5 (seen once) ACCEPTED: brief touch at 39s |
| R8 | E1 (child) lying on E5 (carpet) | state | 44.4, 45.8, 46.8, 47, 48 | 43.8-48.8 (confirmed) |
| R9 | E2 (child) lying on E5 (carpet) | state | 44.4, 45.8, 46.8, 47, 48 | 43.8-48.8 (confirmed) |
| R10 | E1 (child) touching E4 (cloth) | action | 46.8; 51 | 46.3-46.9 (seen once); 50.3-51.7 (seen once) ACCEPTED: brief touch at 46.8s |
| R11 | E2 (child) holding E4 (cloth) | action | 52.4; 54.6 | 51.7-53.2 (seen once); 54.3-54.8 (seen once) |
| R12 | E1 (child) holding E3 (hat) | action | 49.6, 52.4, 54, 54.6 | 48.3-54.8 (start/end rough) |
| R13 | E3 (hat) on E5 (carpet) | state | 44.4, 45.8, 47 | 43.8-48.3 (start/end rough) |
| R14 | E1 (child) sitting on E5 (carpet) | state | 49.6, 51 | 48.8-51.7 (confirmed) |
| R15 | E2 (child) sitting on E5 (carpet) | state | 49.6, 51 | 48.8-51.7 (confirmed) |
| R16 | E4 (cloth) on E6 (fan) | state | 54 | 53.2-54.3 (confirmed) |

**Still open:** R6 23.4-23.4 s (start/end rough); R11 52.4-52.4 s (seen once); R11 54.6-54.6 s (seen once); R12 49.6-54.6 s (start/end rough); R13 44.4-47 s (start/end rough)

**Budget after:** 2 look(s) and 15 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| child **wearing** hat | 0-43.8 |
| child **wearing** cloth | 0-51.7 |
| child **next to** child | 0-54.8 |
| child **hugging** child | 0-32.1, 40.5-43.8 |
| child **hugging** child | 0-27.3, 40.5-43.8 |
| fan **on** carpet | 19.5-33.3, 46.3-46.9, 54.3-54.8 |
| child **touching** child | 36.7-40.5 |
| child **lying on** carpet | 43.8-48.8 |
| child **lying on** carpet | 43.8-48.8 |
| child **touching** cloth | 46.3-46.9, 50.3-51.7 |
| child **holding** cloth | 51.7-54.8 |
| child **holding** hat | 48.3-54.8 |
| hat **on** carpet | 43.8-48.3 |
| child **sitting on** carpet | 48.8-51.7 |
| child **sitting on** carpet | 48.8-51.7 |
| cloth **on** fan | 53.2-54.3 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| child **wearing** hat | 0-35.8, 38.8-43.6 | child **wearing** hat | 0-43.8 | same | same | same | 0.93 | yes |
| child **holding** hat | 51-54.8 | child **holding** cloth | 51.7-54.8 | same | same | close | 0.82 | yes |
| child **lying on** carpet | 43.8-49.2 | child **lying on** carpet | 43.8-48.8, 43.8-48.8 | same | same | same | 0.93 | yes |
| child **lying on** carpet | 43.8-49.2 | child **lying on** carpet | 43.8-48.8, 43.8-48.8 | same | same | same | 0.93 | yes |
| child **in front of** wall | 0-54.8 | child **next to** child | 0-54.8 | same | close | different | 1.00 | no |
| child **in front of** wall | 0-54.8 | child **next to** child | 0-54.8 | same | close | different | 1.00 | no |
| child **kissing** child | 16.8-19 | child **hugging** child | 0-32.1, 40.5-43.8, 0-27.3, 40.5-43.8 | same | close | same | 0.06 | no |
| child **hugging** child | 0-24.2, 26.4-34.2, 40.4-43.8 | child **hugging** child | 0-32.1, 40.5-43.8, 0-27.3, 40.5-43.8 | same | same | same | 0.88 | yes |

**Right: 5 of 8.** Written but matching no human relation (9): child wearing cloth (0-51.7); child next to child (0-54.8); fan on carpet (19.5-33.3, 46.3-46.9, 54.3-54.8); child touching child (36.7-40.5); child touching cloth (46.3-46.9, 50.3-51.7); child holding hat (48.3-54.8); hat on carpet (43.8-48.3); child sitting on carpet (48.8-51.7, 48.8-51.7); cloth on fan (53.2-54.3)
