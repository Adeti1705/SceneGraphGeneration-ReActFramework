# Video 0018_3057666738 (vidor, 90.0 s): every step of version 7

**Looks used:** 4 of 4  |  **frames:** 52 of 52  |  **model calls:** 4  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 43.8%, precision 43.8%; exact words: recall 12.5%  |  **version 5 on this video:** lenient recall 43.8%, precision 43.8%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 0 8 22 28 37 85
- weak peaks (s): 19
- quiet stretches: 43-64 s
- scene cuts (s): 28 29 83 85 86

## Step 2. The code prepares the start

- backbone frames (s): 0, 8.16, 16.33, 24.49, 32.65, 40.82, 48.98, 57.15, 65.31, 73.47, 81.64, 89.8
- budget: 4 looks and 52 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (12):** 0, 8.2, 16.4, 24.4, 32.6, 40.8, 49, 57.2, 65.4, 73.4, 81.6, 89.8 s  (reported back: 12; reply parsed: True)

**New entities:** E1 = baby (baby in a white shirt and light blue pants); E2 = dog (brown and white husky-like dog); E3 = blanket (large olive-green blanket on the floor); E4 = carpet (beige and brown rug on the floor); E5 = floor (brown wooden floor); E6 = toy (orange plush bear toy); E7 = pillow (light green U-shaped nursing pillow)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E1 E2 E3 E4 E5 E6 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E1 next to E2 | E1 touching E2 | - |
| 8.2 | E1 E2 E3 E4 E5 E6 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E1 next to E2 | E2 looking at E1 | - |
| 16.4 | E1 E2 E3 E4 E5 E6 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E1 next to E2 | E1 touching E2; E2 looking at E1 | - |
| 24.4 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E2 | - |
| 32.6 | E1 E2 E3 E4 E5 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E7 on E3; E1 next to E2 | - | - |
| 40.8 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | - | - |
| 49.0 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | - | - |
| 57.2 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | - | - |
| 65.4 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E2 | - |
| 73.4 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | - | - |
| 81.6 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 standing on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | - | - |
| 89.8 | E1 E3 | E1 lying on E3 | - | - |

**Next move:** look: Refine the timing of E1 touching E2, E2 looking at E1, and E2 standing up and leaving.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (baby) lying on E3 (blanket) | state | 0, 8.2, 16.4, 24.4, 32.6, 40.8, 49, 57.2, 65.4, 73.4, 81.6, 89.8 | 0-90 (confirmed) |
| R2 | E2 (dog) lying on E4 (carpet) | state | 0, 8.2, 16.4, 24.4, 32.6, 40.8, 49, 57.2, 65.4, 73.4 | 0-77.5 (start/end rough) |
| R3 | E3 (blanket) on E5 (floor) | state | 0, 8.2, 16.4, 24.4, 32.6, 40.8, 49, 57.2, 65.4, 73.4, 81.6 | 0-85.7 (start/end rough) |
| R4 | E4 (carpet) on E5 (floor) | state | 0, 8.2, 16.4, 24.4, 32.6, 40.8, 49, 57.2, 65.4, 73.4, 81.6 | 0-85.7 (start/end rough) |
| R5 | E6 (toy) on E3 (blanket) | state | 0, 8.2, 16.4, 24.4, 40.8, 49, 57.2, 65.4, 73.4, 81.6 | 0-85.7 (start/end rough) |
| R6 | E1 (baby) next to E2 (dog) | state | 0, 8.2, 16.4, 24.4, 32.6, 40.8, 49, 57.2, 65.4, 73.4, 81.6 | 0-85.7 (start/end rough) |
| R7 | E1 (baby) touching E2 (dog) | action | 0; 16.4; 24.4; 65.4 | 0-4.1 (seen once); 12.3-24.5 (seen once); 16.3-28.5 (seen once); 61.3-69.4 (seen once) |
| R8 | E2 (dog) looking at E1 (baby) | action | 8.2; 16.4 | 4.1-16.3 (seen once); 8.2-20.4 (seen once) |
| R9 | E7 (pillow) on E3 (blanket) | state | 24.4, 32.6, 40.8, 49, 57.2, 65.4, 73.4, 81.6 | 20.4-85.7 (start/end rough) |
| R10 | E2 (dog) standing on E4 (carpet) | state | 81.6 | 77.5-85.7 (start/end rough) |

**Still open:** R2 0-73.4 s (start/end rough); R3 0-81.6 s (start/end rough); R4 0-81.6 s (start/end rough); R5 0-81.6 s (start/end rough); R6 0-81.6 s (start/end rough); R7 0-0 s (seen once); R7 16.4-16.4 s (seen once); R7 24.4-24.4 s (seen once); R7 65.4-65.4 s (seen once); R8 8.2-8.2 s (seen once); R8 16.4-16.4 s (seen once); R9 24.4-81.6 s (start/end rough); R10 81.6-81.6 s (start/end rough)

**Budget after:** 3 look(s) and 40 frame(s) left

## Look 2 (look)

**Why this look:** Refine the timing of E1 touching E2, E2 looking at E1, and E2 standing up and leaving.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 5-12 | 4 | When does E2 look at E1 around 8.2s? | 5.0-12.0 s, 4 frames |
| B | 15-27 | 5 | When does E1 start and stop touching E2? | 15.0-27.0 s, 5 frames |
| C | 75-85 | 5 | When does E2 stand up and leave? | 75.0-85.0 s, 5 frames |

**Frames shown (14):** 5, 7.4, 9.6, 12, 15, 18, 21, 24, 27, 75, 77.6, 80, 82.4, 85 s  (reported back: 14; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 5.0 | E1 E2 E3 E4 E5 E6 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E1 next to E2 | - | - |
| 7.4 | E1 E2 E3 E4 E5 E6 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E1 next to E2 | - | - |
| 9.6 | E1 E2 E3 E4 E5 E6 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E1 next to E2 | E2 licking E1; E2 looking at E1 | - |
| 12.0 | E1 E2 E3 E4 E5 E6 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E1 next to E2 | E2 looking at E1; E1 touching E2 | - |
| 15.0 | E1 E2 E3 E4 E5 E6 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E1 next to E2 | E1 touching E2; E2 looking at E1 | - |
| 18.0 | E1 E2 E3 E4 E5 E6 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E1 next to E2 | E1 touching E2 | - |
| 21.0 | E1 E2 E3 E4 E5 E6 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E1 next to E2 | E1 touching E2 | - |
| 24.0 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E2 | - |
| 27.0 | E1 E2 E3 E5 E6 E7 | E1 lying on E3; E3 on E5; E6 on E3; E7 on E3; E1 next to E2 | - | E1 touching E2 |
| 75.0 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | - | - |
| 77.6 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 standing on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | - | - |
| 80.0 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 standing on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E2 walking on E4 | - |
| 82.4 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 standing on E3; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E2 walking on E3; E1 touching E6 | - |
| 85.0 | E1 E3 E6 E7 | E1 lying on E3; E6 on E3; E7 on E3 | E1 touching E6 | - |

**Next move:** look: Check E2 licking E1 around 9.6s, the strong peak around 37s, and E1 touching E2 around 65.4s.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (baby) lying on E3 (blanket) | state | 0, 5, 7.4, 8.2, 9.6, 12, 15, 16.4, 18, 21, 24, 24.4, 27, 32.6, 40.8, 49, 57.2, 65.4, 73.4, 75, 77.6, 80, 81.6, 82.4, 85, 89.8 | 0-90 (confirmed) |
| R2 | E2 (dog) lying on E4 (carpet) | state | 0, 5, 7.4, 8.2, 9.6, 12, 15, 16.4, 18, 21, 24, 24.4, 32.6, 40.8, 49, 57.2, 65.4, 73.4, 75 | 0-76.3 (start/end rough) |
| R3 | E3 (blanket) on E5 (floor) | state | 0, 5, 7.4, 8.2, 9.6, 12, 15, 16.4, 18, 21, 24, 24.4, 27, 32.6, 40.8, 49, 57.2, 65.4, 73.4, 75, 77.6, 80, 81.6, 82.4 | 0-83.7 (start/end rough) |
| R4 | E4 (carpet) on E5 (floor) | state | 0, 5, 7.4, 8.2, 9.6, 12, 15, 16.4, 18, 21, 24, 24.4, 32.6, 40.8, 49, 57.2, 65.4, 73.4, 75, 77.6, 80, 81.6, 82.4 | 0-83.7 (start/end rough) |
| R5 | E6 (toy) on E3 (blanket) | state | 0, 5, 7.4, 8.2, 9.6, 12, 15, 16.4, 18, 21, 24, 24.4, 27, 40.8, 49, 57.2, 65.4, 73.4, 75, 77.6, 80, 81.6, 82.4, 85 | 0-87.4 (start/end rough) |
| R6 | E1 (baby) next to E2 (dog) | state | 0, 5, 7.4, 8.2, 9.6, 12, 15, 16.4, 18, 21, 24, 24.4, 27, 32.6, 40.8, 49, 57.2, 65.4, 73.4, 75, 77.6, 80, 81.6, 82.4 | 0-83.7 (start/end rough) |
| R7 | E1 (baby) touching E2 (dog) | action | 0; 12, 15, 16.4, 18, 21, 24, 24.4; 65.4 | 0-2.5 (seen once); 10.8-28.5 (start/end rough); 61.3-69.4 (seen once) |
| R8 | E2 (dog) looking at E1 (baby) | action | 8.2, 9.6, 12, 15, 16.4 | 7.8-17.2 (confirmed) |
| R9 | E7 (pillow) on E3 (blanket) | state | 24, 24.4, 27, 32.6, 40.8, 49, 57.2, 65.4, 73.4, 75, 77.6, 80, 81.6, 82.4, 85 | 22.5-87.4 (start/end rough) |
| R10 | E2 (dog) standing on E4 (carpet) | state | 77.6, 80, 81.6 | 76.3-82 (start/end rough) |
| R11 | E2 (dog) licking E1 (baby) | action | 9.6 | 8.9-10.8 (seen once) |
| R12 | E2 (dog) walking on E4 (carpet) | action | 80 | 78.8-80.8 (seen once) |
| R13 | E2 (dog) standing on E3 (blanket) | state | 82.4 | 82-83.7 (start/end rough) |
| R14 | E2 (dog) walking on E3 (blanket) | action | 82.4 | 82-83.7 (seen once) |
| R15 | E1 (baby) touching E6 (toy) | action | 82.4, 85 | 82-87.4 (start/end rough) |

**Still open:** R2 0-75 s (start/end rough); R3 0-82.4 s (start/end rough); R4 0-82.4 s (start/end rough); R5 0-85 s (start/end rough); R6 0-82.4 s (start/end rough); R7 0-0 s (seen once); R7 12-24.4 s (start/end rough); R7 65.4-65.4 s (seen once); R9 24-85 s (start/end rough); R10 77.6-81.6 s (start/end rough); R11 9.6-9.6 s (seen once); R12 80-80 s (seen once); R13 82.4-82.4 s (start/end rough); R14 82.4-82.4 s (seen once); R15 82.4-85 s (start/end rough)

**Budget after:** 2 look(s) and 26 frame(s) left

## Look 3 (look)

**Why this look:** Check E2 licking E1 around 9.6s, the strong peak around 37s, and E1 touching E2 around 65.4s.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 8.5-11 | 4 | When does E2 start and stop licking E1? | 8.5-11.0 s, 4 frames |
| B | 35-42 | 4 | What happens around the strong peak at 37s? | 35.0-42.0 s, 4 frames |
| C | 62-69 | 4 | When does E1 start and stop touching E2 around 65.4s? | 62.0-69.0 s, 4 frames |

**Frames shown (12):** 8.4, 9.4, 10.2, 11, 35, 37.4, 39.6, 42, 62, 64.4, 66.6, 69 s  (reported back: 12; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 8.4 | E1 E2 E3 E4 E5 E6 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E1 next to E2 | E2 looking at E1 | - |
| 9.4 | E1 E2 E3 E4 E5 E6 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E1 next to E2 | E2 looking at E1; E2 licking E1 | - |
| 10.2 | E1 E2 E3 E4 E5 E6 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E1 next to E2 | E2 looking at E1; E2 licking E1 | - |
| 11.0 | E1 E2 E3 E4 E5 E6 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E1 next to E2 | E2 looking at E1; E1 touching E2 | - |
| 35.0 | E1 E2 E3 E4 E5 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E7 on E3; E1 next to E2 | - | - |
| 37.4 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | - | - |
| 39.6 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | - | - |
| 42.0 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 looking at E2 | - |
| 62.0 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | - | - |
| 64.4 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 looking at E2 | - |
| 66.6 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E2 | - |
| 69.0 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 lying on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E2 | - |

**Next move:** look: Use the final look to resolve the open actions around 77-86s (E2 standing/walking, E1 touching E6) and around 23-28s (E1 touching E2 end and 28s peak).

**Notebook after look 3:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (baby) lying on E3 (blanket) | state | 0, 5, 7.4, 8.2, 8.4, 9.4, 9.6, 10.2, 11, 12, 15, 16.4, 18, 21, 24, 24.4, 27, 32.6, 35, 37.4, 39.6, 40.8, 42, 49, 57.2, 62, 64.4, 65.4, 66.6, 69, 73.4, 75, 77.6, 80, 81.6, 82.4, 85, 89.8 | 0-90 (confirmed) |
| R2 | E2 (dog) lying on E4 (carpet) | state | 0, 5, 7.4, 8.2, 8.4, 9.4, 9.6, 10.2, 11, 12, 15, 16.4, 18, 21, 24, 24.4, 32.6, 35, 37.4, 39.6, 40.8, 42, 49, 57.2, 62, 64.4, 65.4, 66.6, 69, 73.4, 75 | 0-76.3 (start/end rough) |
| R3 | E3 (blanket) on E5 (floor) | state | 0, 5, 7.4, 8.2, 8.4, 9.4, 9.6, 10.2, 11, 12, 15, 16.4, 18, 21, 24, 24.4, 27, 32.6, 35, 37.4, 39.6, 40.8, 42, 49, 57.2, 62, 64.4, 65.4, 66.6, 69, 73.4, 75, 77.6, 80, 81.6, 82.4 | 0-83.7 (start/end rough) |
| R4 | E4 (carpet) on E5 (floor) | state | 0, 5, 7.4, 8.2, 8.4, 9.4, 9.6, 10.2, 11, 12, 15, 16.4, 18, 21, 24, 24.4, 32.6, 35, 37.4, 39.6, 40.8, 42, 49, 57.2, 62, 64.4, 65.4, 66.6, 69, 73.4, 75, 77.6, 80, 81.6, 82.4 | 0-83.7 (start/end rough) |
| R5 | E6 (toy) on E3 (blanket) | state | 0, 5, 7.4, 8.2, 8.4, 9.4, 9.6, 10.2, 11, 12, 15, 16.4, 18, 21, 24, 24.4, 27, 37.4, 39.6, 40.8, 42, 49, 57.2, 62, 64.4, 65.4, 66.6, 69, 73.4, 75, 77.6, 80, 81.6, 82.4, 85 | 0-87.4 (start/end rough) |
| R6 | E1 (baby) next to E2 (dog) | state | 0, 5, 7.4, 8.2, 8.4, 9.4, 9.6, 10.2, 11, 12, 15, 16.4, 18, 21, 24, 24.4, 27, 32.6, 35, 37.4, 39.6, 40.8, 42, 49, 57.2, 62, 64.4, 65.4, 66.6, 69, 73.4, 75, 77.6, 80, 81.6, 82.4 | 0-83.7 (start/end rough) |
| R7 | E1 (baby) touching E2 (dog) | action | 0; 11, 12, 15, 16.4, 18, 21, 24, 24.4; 65.4, 66.6, 69 | 0-2.5 (seen once); 10.6-28.5 (start/end rough); 64.9-71.2 (start/end rough) |
| R8 | E2 (dog) looking at E1 (baby) | action | 8.2, 8.4, 9.4, 9.6, 10.2, 11, 12, 15, 16.4 | 7.8-17.2 (confirmed) |
| R9 | E7 (pillow) on E3 (blanket) | state | 24, 24.4, 27, 32.6, 35, 37.4, 39.6, 40.8, 42, 49, 57.2, 62, 64.4, 65.4, 66.6, 69, 73.4, 75, 77.6, 80, 81.6, 82.4, 85 | 22.5-87.4 (start/end rough) |
| R10 | E2 (dog) standing on E4 (carpet) | state | 77.6, 80, 81.6 | 76.3-82 (start/end rough) |
| R11 | E2 (dog) licking E1 (baby) | action | 9.4, 9.6, 10.2 | 8.9-10.6 (confirmed) |
| R12 | E2 (dog) walking on E4 (carpet) | action | 80 | 78.8-80.8 (seen once) |
| R13 | E2 (dog) standing on E3 (blanket) | state | 82.4 | 82-83.7 (start/end rough) |
| R14 | E2 (dog) walking on E3 (blanket) | action | 82.4 | 82-83.7 (seen once) |
| R15 | E1 (baby) touching E6 (toy) | action | 82.4, 85 | 82-87.4 (start/end rough) |
| R16 | E1 (baby) looking at E2 (dog) | action | 42; 64.4 | 41.4-45.5 (seen once); 63.2-64.9 (seen once) |

**Still open:** R2 0-75 s (start/end rough); R3 0-82.4 s (start/end rough); R4 0-82.4 s (start/end rough); R5 0-85 s (start/end rough); R6 0-82.4 s (start/end rough); R7 0-0 s (seen once); R7 11-24.4 s (start/end rough); R7 65.4-69 s (start/end rough); R9 24-85 s (start/end rough); R10 77.6-81.6 s (start/end rough); R12 80-80 s (seen once); R13 82.4-82.4 s (start/end rough); R14 82.4-82.4 s (seen once); R15 82.4-85 s (start/end rough); R16 42-42 s (seen once); R16 64.4-64.4 s (seen once)

**Budget after:** 1 look(s) and 14 frame(s) left

## Look 4 (look)

**Why this look:** Use the final look to resolve the open actions around 77-86s (E2 standing/walking, E1 touching E6) and around 23-28s (E1 touching E2 end and 28s peak).

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 23-28.5 | 6 | When does E1 stop touching E2 and what happens at the 28s peak? | 23.0-28.5 s, 6 frames |
| B | 77-86 | 8 | When does E2 stand and walk on E4 and E3, and when does E1 touch E6? | 77.0-86.0 s, 8 frames |

**Frames shown (14):** 23, 24, 25.2, 26.4, 27.4, 28.4, 77, 78.2, 79.6, 80.8, 82.2, 83.4, 84.8, 86 s  (reported back: 14; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 23.0 | E1 E2 E3 E5 E6 E7 | E1 lying on E3; E3 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E2 | - |
| 24.0 | E1 E2 E3 E5 E6 E7 | E1 lying on E3; E3 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E2 | - |
| 25.2 | E1 E2 E3 E5 E6 E7 | E1 lying on E3; E3 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E2 | - |
| 26.4 | E1 E2 E3 E5 E6 E7 | E1 lying on E3; E3 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E2 | - |
| 27.4 | E1 E2 E3 E5 E6 E7 | E1 lying on E3; E3 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E2 | - |
| 28.4 | E1 E2 E3 E5 E6 E7 | E1 lying on E3; E3 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E2 | - |
| 77.0 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 standing on E4; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E6 | - |
| 78.2 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 standing on E4; E2 standing on E3; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E6 | - |
| 79.6 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 standing on E4; E2 standing on E3; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E6 | - |
| 80.8 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 standing on E4; E2 standing on E3; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E2 walking on E4; E2 walking on E3; E1 touching E6 | - |
| 82.2 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E2 standing on E4; E2 standing on E3; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E2 walking on E4; E2 walking on E3; E1 touching E6 | - |
| 83.4 | E1 E2 E3 E4 E5 E6 E7 | E1 lying on E3; E3 on E5; E4 on E5; E6 on E3; E7 on E3; E1 next to E2 | E1 touching E6 | - |
| 84.8 | E1 E3 E5 E6 E7 | E1 lying on E3; E3 on E5; E6 on E3; E7 on E3 | E1 touching E6 | - |
| 86.0 | E1 E3 E4 | E1 lying on E3 | - | - |

**Next move:** answer: Budget is spent and all key windows have been inspected.

**Notebook after look 4:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E1 (baby) lying on E3 (blanket) | state | 0, 5, 7.4, 8.2, 8.4, 9.4, 9.6, 10.2, 11, 12, 15, 16.4, 18, 21, 23, 24, 24.4, 25.2, 26.4, 27, 27.4, 28.4, 32.6, 35, 37.4, 39.6, 40.8, 42, 49, 57.2, 62, 64.4, 65.4, 66.6, 69, 73.4, 75, 77, 77.6, 78.2, 79.6, 80, 80.8, 81.6, 82.2, 82.4, 83.4, 84.8, 85, 86, 89.8 | 0-90 (confirmed) |
| R2 | E2 (dog) lying on E4 (carpet) | state | 0, 5, 7.4, 8.2, 8.4, 9.4, 9.6, 10.2, 11, 12, 15, 16.4, 18, 21, 24, 24.4, 32.6, 35, 37.4, 39.6, 40.8, 42, 49, 57.2, 62, 64.4, 65.4, 66.6, 69, 73.4, 75 | 0-76 (confirmed) |
| R3 | E3 (blanket) on E5 (floor) | state | 0, 5, 7.4, 8.2, 8.4, 9.4, 9.6, 10.2, 11, 12, 15, 16.4, 18, 21, 23, 24, 24.4, 25.2, 26.4, 27, 27.4, 28.4, 32.6, 35, 37.4, 39.6, 40.8, 42, 49, 57.2, 62, 64.4, 65.4, 66.6, 69, 73.4, 75, 77, 77.6, 78.2, 79.6, 80, 80.8, 81.6, 82.2, 82.4, 83.4, 84.8 | 0-84.9 (confirmed) |
| R4 | E4 (carpet) on E5 (floor) | state | 0, 5, 7.4, 8.2, 8.4, 9.4, 9.6, 10.2, 11, 12, 15, 16.4, 18, 21, 24, 24.4, 32.6, 35, 37.4, 39.6, 40.8, 42, 49, 57.2, 62, 64.4, 65.4, 66.6, 69, 73.4, 75, 77, 77.6, 78.2, 79.6, 80, 80.8, 81.6, 82.2, 82.4, 83.4 | 0-84.1 (confirmed) |
| R5 | E6 (toy) on E3 (blanket) | state | 0, 5, 7.4, 8.2, 8.4, 9.4, 9.6, 10.2, 11, 12, 15, 16.4, 18, 21, 23, 24, 24.4, 25.2, 26.4, 27, 27.4, 28.4, 37.4, 39.6, 40.8, 42, 49, 57.2, 62, 64.4, 65.4, 66.6, 69, 73.4, 75, 77, 77.6, 78.2, 79.6, 80, 80.8, 81.6, 82.2, 82.4, 83.4, 84.8, 85 | 0-85.5 (confirmed) |
| R6 | E1 (baby) next to E2 (dog) | state | 0, 5, 7.4, 8.2, 8.4, 9.4, 9.6, 10.2, 11, 12, 15, 16.4, 18, 21, 23, 24, 24.4, 25.2, 26.4, 27, 27.4, 28.4, 32.6, 35, 37.4, 39.6, 40.8, 42, 49, 57.2, 62, 64.4, 65.4, 66.6, 69, 73.4, 75, 77, 77.6, 78.2, 79.6, 80, 80.8, 81.6, 82.2, 82.4, 83.4 | 0-84.1 (confirmed) |
| R7 | E1 (baby) touching E2 (dog) | action | 0; 11, 12, 15, 16.4, 18, 21, 23, 24, 24.4, 25.2, 26.4, 27.4, 28.4; 65.4, 66.6, 69 | 0-2.5 (seen once); 10.6-30.5 (start/end rough); 64.9-71.2 (start/end rough) |
| R8 | E2 (dog) looking at E1 (baby) | action | 8.2, 8.4, 9.4, 9.6, 10.2, 11, 12, 15, 16.4 | 7.8-17.2 (confirmed) |
| R9 | E7 (pillow) on E3 (blanket) | state | 23, 24, 24.4, 25.2, 26.4, 27, 27.4, 28.4, 32.6, 35, 37.4, 39.6, 40.8, 42, 49, 57.2, 62, 64.4, 65.4, 66.6, 69, 73.4, 75, 77, 77.6, 78.2, 79.6, 80, 80.8, 81.6, 82.2, 82.4, 83.4, 84.8, 85 | 22-85.5 (confirmed) |
| R10 | E2 (dog) standing on E4 (carpet) | state | 77, 77.6, 78.2, 79.6, 80, 80.8, 81.6, 82.2 | 76-82.3 (confirmed) |
| R11 | E2 (dog) licking E1 (baby) | action | 9.4, 9.6, 10.2 | 8.9-10.6 (confirmed) |
| R12 | E2 (dog) walking on E4 (carpet) | action | 80, 80.8; 82.2 | 79.8-81.2 (confirmed); 81.9-82.3 (seen once) |
| R13 | E2 (dog) standing on E3 (blanket) | state | 78.2, 79.6; 80.8; 82.2, 82.4 | 77.9-79.8 (confirmed); 80.4-81.2 (confirmed); 81.9-82.9 (confirmed) |
| R14 | E2 (dog) walking on E3 (blanket) | action | 80.8; 82.2, 82.4 | 80.4-81.2 (seen once); 81.9-82.9 (confirmed) |
| R15 | E1 (baby) touching E6 (toy) | action | 77; 78.2, 79.6; 80.8; 82.2, 82.4, 83.4, 84.8, 85 | 76-77.3 (seen once); 77.9-79.8 (confirmed); 80.4-81.2 (seen once); 81.9-85.5 (confirmed) |
| R16 | E1 (baby) looking at E2 (dog) | action | 42; 64.4 | 41.4-45.5 (seen once); 63.2-64.9 (seen once) |

**Still open:** R7 0-0 s (seen once); R7 11-28.4 s (start/end rough); R7 65.4-69 s (start/end rough); R12 82.2-82.2 s (seen once); R14 80.8-80.8 s (seen once); R15 77-77 s (seen once); R15 80.8-80.8 s (seen once); R16 42-42 s (seen once); R16 64.4-64.4 s (seen once)

**Budget after:** 0 look(s) and 0 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| baby **lying on** blanket | 0-90 |
| dog **lying on** carpet | 0-76 |
| blanket **on** floor | 0-84.9 |
| carpet **on** floor | 0-84.1 |
| toy **on** blanket | 0-85.5 |
| baby **next to** dog | 0-84.1 |
| baby **touching** dog | 0-2.5, 10.6-30.5, 64.9-71.2 |
| dog **looking at** baby | 7.8-17.2 |
| pillow **on** blanket | 22-85.5 |
| dog **standing on** carpet | 76-82.3 |
| dog **licking** baby | 8.9-10.6 |
| dog **walking on** carpet | 79.8-82.3 |
| dog **standing on** blanket | 77.9-82.9 |
| dog **walking on** blanket | 80.4-82.9 |
| baby **touching** toy | 76-85.5 |
| baby **looking at** dog | 41.4-45.5, 63.2-64.9 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| dog **lying on** towel | 0-75 | dog **lying on** carpet | 0-76 | same | same | close | 0.99 | yes |
| dog **sitting on** towel | 75-77.2 | dog **standing on** carpet | 76-82.3 | same | close | close | 0.16 | no |
| dog **walking on** towel | 77.2-83.8 | dog **standing on** blanket | 77.9-82.9 | same | close | close | 0.76 | yes |
| dog **licking** baby | 9.4-10.6 | dog **licking** baby | 8.9-10.6 | same | same | same | 0.71 | yes |
| baby **lying on** towel | 0-90 | baby **lying on** blanket | 0-90 | same | same | close | 1.00 | yes |
| baby **touching** dog | 0-31.6 | baby **touching** dog | 0-2.5, 10.6-30.5, 64.9-71.2 | same | same | same | 0.59 | yes |
| baby **next to** toy | 57.6-62.2 | baby **touching** toy | 76-85.5 | same | close | same | 0.00 | no |
| baby **next to** toy | 68.4-90 | baby **touching** toy | 76-85.5 | same | close | same | 0.44 | no |
| baby **lying on** dog | 65-70.4 | baby **touching** dog | 0-2.5, 10.6-30.5, 64.9-71.2 | same | close | same | 0.19 | no |
| towel **lying on** floor | 0-90 | blanket **on** floor | 0-84.9 | close | close | same | 0.94 | yes |
| toy **lying on** towel | 0-90 | toy **on** blanket | 0-85.5 | same | close | close | 0.95 | yes |
| toy **lying on** towel | 0-90 | toy **on** blanket | 0-85.5 | same | close | close | 0.95 | yes |
| toy **next to** toy | 0-90 | (nothing close) |  |  |  |  |  | no |
| toy **lying on** towel | 0-90 | toy **on** blanket | 0-85.5 | same | close | close | 0.95 | yes |
| toy **lying on** towel | 0-90 | toy **on** blanket | 0-85.5 | same | close | close | 0.95 | yes |
| chair **standing on** floor | 0-90 | (nothing close) |  |  |  |  |  | no |

**Right: 10 of 16.** Written but matching no human relation (9): carpet on floor (0-84.1); baby next to dog (0-84.1); dog looking at baby (7.8-17.2); pillow on blanket (22-85.5); dog standing on carpet (76-82.3); dog walking on carpet (79.8-82.3); dog walking on blanket (80.4-82.9); baby touching toy (76-85.5); baby looking at dog (41.4-45.5, 63.2-64.9)
