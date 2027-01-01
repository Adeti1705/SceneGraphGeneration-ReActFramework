# Video a95dcb11-e878-47c0-9a3a-c2252aae40ba (ego4d, 308.0 s): every step of version 7

**Looks used:** 4 of 4  |  **frames:** 66 of 72  |  **model calls:** 4  |  **finish:** agent answered

**Score @ tIoU 0.5:** lenient words: recall 53.3%, precision 42.1%; exact words: recall 33.3%  |  **version 5 on this video:** lenient recall 26.7%, precision 13.3%

## Step 1. The code measures the change (no model call)

- source: built-in change scan, 1 per s (pixels)
- strong peaks (s): 3 6 8 12 19 27 34 37 40 132 135 174 178 184 189 197 232 253 259 294
- weak peaks (s): 267
- quiet stretches: 44-86 s, 98-126 s, 138-162 s, 212-228 s, 271-280 s
- scene cuts (s): 1 2 3 4 5 6 7 8 9 10 11 12 13 14 17 18 19 20 21 22 27 28 29 30 34 35 36 37 38 40 41 42 132 133 134 135 136 137 174 175 177 178 179 180 181 183 184 185 188 189 190 193 194 197 198 231 232 233 248 253 254 259 260 267 268 269 292 293 294 295 296 297 298 300

## Step 2. The code prepares the start

- backbone frames (s): 0, 20.52, 41.04, 61.56, 82.08, 102.6, 123.12, 143.64, 164.16, 184.68, 205.2, 225.72, 246.24, 266.76, 287.28, 307.8
- budget: 4 looks and 72 frames (auto: 16 + 0.4 x seconds, 32..72); at most 32 frames and 6 windows per look
- notebook: empty

## Look 1 (overview)

**Why this look:** Start: look at evenly spread frames over the whole video.

**Frames shown (16):** 0, 20.6, 41, 61.6, 82, 102.6, 123.2, 143.6, 164.2, 184.6, 205.2, 225.8, 246.2, 266.8, 287.2, 307.8 s  (reported back: 16; reply parsed: True)

**New entities:** E1 = adult (person in pink shirt and dark shorts); E2 = floor (tiled kitchen floor); E3 = countertop (white kitchen countertop); E4 = board (green cutting board); E5 = knife (kitchen knife with black handle); E6 = sink (metal kitchen sink); E7 = faucet (metal kitchen faucet); E8 = dustbin (small white trash bin); E9 = oven (stainless steel oven); E10 = vegetable (white daikon radish); E11 = others (pink vegetable peeler); E12 = bowl (white bowl)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E2 E3 E4 E5 E6 E7 E8 E9 | E4 on E3; E5 on E4; E7 over E6; E8 on E2 | - | - |
| 20.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 | E1 standing on E2; E4 on E3; E5 on E4; E7 over E6; E8 on E2 | E1 holding E10 | - |
| 41.0 | E1 E2 E8 E9 E11 | E1 standing on E2; E8 on E2 | E1 holding E11 | - |
| 61.6 | E1 E2 E8 E9 E10 E11 | E1 standing on E2; E8 on E2 | E1 holding E10; E1 holding E11; E1 peeling E10 | - |
| 82.0 | E1 E2 E8 E9 E10 E11 | E1 standing on E2; E8 on E2 | E1 holding E10; E1 holding E11; E1 peeling E10 | - |
| 102.6 | E1 E2 E8 E9 E10 E11 | E1 standing on E2; E8 on E2 | E1 holding E10; E1 holding E11; E1 peeling E10 | - |
| 123.2 | E1 E2 E8 E9 E10 E11 | E1 standing on E2; E8 on E2 | E1 holding E10; E1 holding E11; E1 peeling E10 | - |
| 143.6 | E1 E2 E8 E9 E10 E11 | E1 standing on E2; E8 on E2 | E1 holding E10; E1 holding E11; E1 peeling E10 | - |
| 164.2 | E1 E2 E8 E9 E10 E11 | E1 standing on E2; E8 on E2 | E1 holding E10; E1 holding E11; E1 peeling E10 | - |
| 184.6 | E1 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E5 on E4; E11 on E4; E7 over E6; E10 on E4 | E1 holding E10; E1 washing E10 | - |
| 205.2 | E1 E2 E3 E4 E5 E6 E7 E9 E10 E11 | E4 on E3; E11 on E4; E7 over E6; E10 on E4 | E1 holding E5; E1 touching E10; E1 cutting E10 | - |
| 225.8 | E1 E2 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E11 on E4; E7 over E6; E10 on E4 | E1 holding E5; E1 touching E10; E1 cutting E10 | - |
| 246.2 | E1 E2 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E5 on E4; E11 on E4; E7 over E6; E10 on E4 | - | - |
| 266.8 | E1 E2 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E11 on E4; E7 over E6; E10 on E4 | E1 holding E5; E1 touching E10; E1 cutting E10 | - |
| 287.2 | E1 E2 E3 E4 E5 E6 E7 E9 E10 E11 | E4 on E3; E11 on E4; E7 over E6; E10 on E4 | E1 holding E5; E1 touching E10; E1 cutting E10 | - |
| 307.8 | E1 E2 E3 E4 E5 E6 E7 E9 E10 E11 E12 | E4 on E3; E5 on E4; E11 on E4; E7 over E6; E10 on E4; E12 on E3 | E1 holding E10; E1 touching E12 | - |

**Next move:** look: Refine boundaries of washing E10, cutting E10, and putting E10 into E12.

**Notebook after look 1:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E4 (board) on E3 (countertop) | state | 0, 20.6, 184.6, 205.2, 225.8, 246.2, 266.8, 287.2, 307.8 | 0-308 (confirmed) |
| R2 | E5 (knife) on E4 (board) | state | 0, 20.6, 184.6; 246.2; 307.8 | 0-194.9 (start/end rough); 236-256.5 (start/end rough); 297.5-308 (start/end rough) |
| R3 | E7 (faucet) over E6 (sink) | state | 0, 20.6, 184.6, 205.2, 225.8, 246.2, 266.8, 287.2, 307.8 | 0-308 (confirmed) |
| R4 | E8 (dustbin) on E2 (floor) | state | 0, 20.6, 41, 61.6, 82, 102.6, 123.2, 143.6, 164.2 | 0-174.4 (start/end rough) |
| R5 | E1 (adult) standing on E2 (floor) | state | 20.6, 41, 61.6, 82, 102.6, 123.2, 143.6, 164.2 | 10.3-184.7 (start/end rough) |
| R6 | E1 (adult) holding E10 (vegetable) | action | 20.6; 61.6; 82; 102.6; 123.2; 143.6; 164.2; 184.6; 307.8 | 10.3-112.9 (seen once); 51.3-133.4 (seen once); 71.8-143.6 (seen once); 92.3-153.9 (seen once); 112.9-164.2 (seen once); 133.4-174.4 (seen once); 153.9-184.7 (seen once); 174.4-194.9 (seen once); 297.5-308 (seen once) |
| R7 | E1 (adult) holding E11 (others) | action | 41; 61.6; 82; 102.6; 123.2; 143.6; 164.2 | 30.8-112.8 (seen once); 51.3-123.1 (seen once); 71.8-133.3 (seen once); 92.3-143.6 (seen once); 112.9-153.9 (seen once); 133.4-164.1 (seen once); 153.9-174.4 (seen once) |
| R8 | E1 (adult) peeling E10 (vegetable) | action | 61.6; 82; 102.6; 123.2; 143.6; 164.2 | 41.1-123.1 (seen once); 51.3-133.3 (seen once); 61.6-143.6 (seen once); 71.9-153.9 (seen once); 82.1-164.1 (seen once); 92.4-174.4 (seen once) |
| R9 | E11 (others) on E4 (board) | state | 184.6, 205.2, 225.8, 246.2, 266.8, 287.2, 307.8 | 174.4-308 (start/end rough) |
| R10 | E10 (vegetable) on E4 (board) | state | 184.6, 205.2, 225.8, 246.2, 266.8, 287.2, 307.8 | 102.6-308 (start/end rough) |
| R11 | E1 (adult) washing E10 (vegetable) | action | 184.6 | 174.4-194.9 (seen once) |
| R12 | E1 (adult) holding E5 (knife) | action | 205.2; 225.8; 266.8; 287.2 | 194.9-225.7 (seen once); 205.2-236 (seen once); 256.5-287.3 (seen once); 266.7-297.5 (seen once) |
| R13 | E1 (adult) touching E10 (vegetable) | action | 205.2; 225.8; 266.8; 287.2 | 194.9-225.7 (seen once); 205.2-236 (seen once); 256.5-287.3 (seen once); 266.7-297.5 (seen once) |
| R14 | E1 (adult) cutting E10 (vegetable) | action | 205.2; 225.8; 266.8; 287.2 | 194.9-225.7 (seen once); 205.2-236 (seen once); 256.5-287.3 (seen once); 266.7-297.5 (seen once) |
| R15 | E12 (bowl) on E3 (countertop) | state | 307.8 | 297.5-308 (start/end rough) |
| R16 | E1 (adult) touching E12 (bowl) | action | 307.8 | 297.5-308 (seen once) |

**Still open:** R2 0-184.6 s (start/end rough); R2 246.2-246.2 s (start/end rough); R2 307.8-307.8 s (start/end rough); R4 0-164.2 s (start/end rough); R5 20.6-164.2 s (start/end rough); R6 20.6-20.6 s (seen once); R6 61.6-61.6 s (seen once); R6 82-82 s (seen once); R6 102.6-102.6 s (seen once); R6 123.2-123.2 s (seen once); R6 143.6-143.6 s (seen once); R6 164.2-164.2 s (seen once); R6 184.6-184.6 s (seen once); R6 307.8-307.8 s (seen once); R7 41-41 s (seen once); R7 61.6-61.6 s (seen once); R7 82-82 s (seen once); R7 102.6-102.6 s (seen once); R7 123.2-123.2 s (seen once); R7 143.6-143.6 s (seen once); R7 164.2-164.2 s (seen once); R8 61.6-61.6 s (seen once); R8 82-82 s (seen once); R8 102.6-102.6 s (seen once); R8 123.2-123.2 s (seen once); R8 143.6-143.6 s (seen once); R8 164.2-164.2 s (seen once); R9 184.6-307.8 s (start/end rough); R10 184.6-307.8 s (start/end rough); R11 184.6-184.6 s (seen once); R12 205.2-205.2 s (seen once); R12 225.8-225.8 s (seen once); R12 266.8-266.8 s (seen once); R12 287.2-287.2 s (seen once); R13 205.2-205.2 s (seen once); R13 225.8-225.8 s (seen once); R13 266.8-266.8 s (seen once); R13 287.2-287.2 s (seen once); R14 205.2-205.2 s (seen once); R14 225.8-225.8 s (seen once); R14 266.8-266.8 s (seen once); R14 287.2-287.2 s (seen once); R15 307.8-307.8 s (start/end rough); R16 307.8-307.8 s (seen once)

**Budget after:** 3 look(s) and 56 frame(s) left

## Look 2 (look)

**Why this look:** Refine boundaries of washing E10, cutting E10, and putting E10 into E12.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 173-184 | 5 | When does E1 stop peeling and start washing E10? | 173.0-184.0 s, 5 frames |
| B | 188-200 | 5 | When does E1 stop washing E10 and start cutting E10? | 188.0-200.0 s, 5 frames |
| C | 231-261 | 6 | When does E1 pause and resume cutting E10? | 231.0-261.0 s, 6 frames |
| D | 292-302 | 5 | When does E1 stop cutting E10 and start putting E10 into E12? | 292.0-302.0 s, 5 frames |

**Frames shown (21):** 173, 175.8, 178.4, 181.2, 184, 188, 191, 194, 197, 200, 231, 237, 243, 249, 255, 261, 292, 294.4, 297, 299.6, 302 s  (reported back: 21; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 173.0 | E1 E2 E8 E9 E10 E11 | E8 on E2; E1 standing on E2 | E1 holding E10; E1 holding E11 | - |
| 175.8 | E1 E2 E8 E9 E10 E11 | E8 on E2; E1 standing on E2 | E1 holding E10; E1 holding E11 | - |
| 178.4 | E1 E2 E3 E4 E5 E6 E7 E8 E10 E11 | E4 on E3; E5 on E4; E7 over E6; E8 on E2; E10 on E4; E1 standing on E2 | E1 holding E11 | - |
| 181.2 | E1 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E5 on E4; E7 over E6; E10 on E4; E11 on E4 | E1 holding E10; E1 washing E10 | - |
| 184.0 | E1 E2 E3 E4 E5 E6 E7 E8 E10 E11 | E4 on E3; E5 on E4; E7 over E6; E8 on E2; E10 on E4; E11 on E4 | E1 touching E10 | - |
| 188.0 | E1 E2 E3 E4 E5 E6 E7 E9 E10 E11 | E4 on E3; E5 on E4; E7 over E6; E10 on E4; E11 on E4 | E1 holding E10 | - |
| 191.0 | E1 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E7 over E6; E10 on E4; E11 on E4 | E1 holding E5; E1 touching E10 | - |
| 194.0 | E1 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E7 over E6; E10 on E4; E11 on E4 | E1 holding E5; E1 touching E10; E1 cutting E10 | - |
| 197.0 | E1 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E7 over E6; E10 on E4; E11 on E4 | E1 holding E5; E1 holding E10 | - |
| 200.0 | E1 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E7 over E6; E10 on E4; E11 on E4 | E1 holding E5; E1 touching E10; E1 cutting E10 | - |
| 231.0 | E1 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E7 over E6; E10 on E4; E11 on E4 | E1 holding E5; E1 touching E10 | - |
| 237.0 | E1 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E5 on E4; E7 over E6; E10 on E4; E11 on E4 | E1 holding E10 | - |
| 243.0 | E1 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E5 on E4; E7 over E6; E10 on E4; E11 on E4 | E1 holding E10 | - |
| 249.0 | E1 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E7 over E6; E10 on E4; E11 on E4 | E1 holding E5; E1 touching E10 | - |
| 255.0 | E1 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E7 over E6; E10 on E4; E11 on E4 | E1 holding E5; E1 touching E10; E1 cutting E10 | - |
| 261.0 | E1 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E7 over E6; E10 on E4; E11 on E4 | E1 holding E5; E1 touching E10; E1 cutting E10 | - |
| 292.0 | E1 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E7 over E6; E10 on E4; E11 on E4 | E1 holding E5; E1 touching E10; E1 cutting E10 | - |
| 294.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E4 on E3; E5 on E4; E7 over E6; E8 on E2; E10 on E4; E11 on E4; E1 standing on E2 | E1 touching E3 | - |
| 297.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E4 on E3; E5 on E4; E7 over E6; E8 on E2; E10 on E4; E11 on E4 | E1 holding E12 | - |
| 299.6 | E1 E3 E4 E5 E6 E7 E10 E11 E12 | E4 on E3; E5 on E4; E7 over E6; E10 on E4; E11 on E4; E12 on E3 | E1 touching E10 | - |
| 302.0 | E1 E3 E4 E5 E6 E7 E10 E11 E12 | E4 on E3; E5 on E4; E7 over E6; E10 on E4; E11 on E4; E12 on E3 | E1 touching E12 | - |

**Next move:** look: Check the strong peaks at 0-42 s to resolve when E1 enters, starts holding E10, holding E11, and peeling E10.

**Notebook after look 2:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E4 (board) on E3 (countertop) | state | 0, 20.6, 178.4, 181.2, 184, 184.6, 188, 191, 194, 197, 200, 205.2, 225.8, 231, 237, 243, 246.2, 249, 255, 261, 266.8, 287.2, 292, 294.4, 297, 299.6, 302, 307.8 | 0-308 (confirmed) |
| R2 | E5 (knife) on E4 (board) | state | 0, 20.6, 178.4, 181.2, 184, 184.6, 188; 237, 243, 246.2; 294.4, 297, 299.6, 302, 307.8 | 0-189.5 (start/end rough); 234-247.6 (start/end rough); 293.2-308 (start/end rough) |
| R3 | E7 (faucet) over E6 (sink) | state | 0, 20.6, 178.4, 181.2, 184, 184.6, 188, 191, 194, 197, 200, 205.2, 225.8, 231, 237, 243, 246.2, 249, 255, 261, 266.8, 287.2, 292, 294.4, 297, 299.6, 302, 307.8 | 0-308 (confirmed) |
| R4 | E8 (dustbin) on E2 (floor) | state | 0, 20.6, 41, 61.6, 82, 102.6, 123.2, 143.6, 164.2, 173, 175.8, 178.4, 184, 294.4, 297 | 0-298.3 (start/end rough) |
| R5 | E1 (adult) standing on E2 (floor) | state | 20.6, 41, 61.6, 82, 102.6, 123.2, 143.6, 164.2, 173, 175.8, 178.4; 294.4 | 10.3-181.2 (start/end rough); 290.8-295.7 (start/end rough) |
| R6 | E1 (adult) holding E10 (vegetable) | action | 20.6; 61.6; 82; 102.6; 123.2; 143.6; 164.2; 173, 175.8; 181.2; 184.6; 188; 197; 237; 243; 307.8 | 10.3-99.5 (seen once); 51.3-120 (seen once); 71.8-130.2 (seen once); 92.3-140.5 (seen once); 112.9-150.8 (seen once); 133.4-161 (seen once); 153.9-171.3 (seen once); 168.6-177.1 (start/end rough); 179.8-182.6 (seen once); 184.3-187.8 (seen once); 186-189.5 (seen once); 195.5-198.5 (seen once); 234-241.6 (seen once); 237-244.6 (seen once); 304.9-308 (seen once) |
| R7 | E1 (adult) holding E11 (others) | action | 41; 61.6; 82; 102.6; 123.2; 143.6; 164.2; 173, 175.8, 178.4 | 30.8-111.1 (seen once); 51.3-121.4 (seen once); 71.8-131.6 (seen once); 92.3-141.9 (seen once); 112.9-152.2 (seen once); 133.4-162.4 (seen once); 153.9-172.7 (seen once); 168.6-179.8 (start/end rough) |
| R8 | E1 (adult) peeling E10 (vegetable) | action | 61.6; 82; 102.6; 123.2; 143.6; 164.2 | 41.1-117.3 (seen once); 51.3-127.5 (seen once); 61.6-137.8 (seen once); 71.9-148.1 (seen once); 82.1-158.3 (seen once); 92.4-168.6 (seen once) |
| R9 | E11 (others) on E4 (board) | state | 181.2, 184, 184.6, 188, 191, 194, 197, 200, 205.2, 225.8, 231, 237, 243, 246.2, 249, 255, 261, 266.8, 287.2, 292, 294.4, 297, 299.6, 302, 307.8 | 179.8-308 (start/end rough) |
| R10 | E10 (vegetable) on E4 (board) | state | 178.4, 181.2, 184, 184.6, 188, 191, 194, 197, 200, 205.2, 225.8, 231, 237, 243, 246.2, 249, 255, 261, 266.8, 287.2, 292, 294.4, 297, 299.6, 302, 307.8 | 99.5-308 (start/end rough) |
| R11 | E1 (adult) washing E10 (vegetable) | action | 181.2; 184.6 | 179.8-182.6 (seen once); 184.3-186.3 (seen once) |
| R12 | E1 (adult) holding E5 (knife) | action | 191, 194, 197, 200; 205.2; 225.8; 231; 249; 255; 261; 266.8; 287.2; 292 | 189.5-218.5 (start/end rough); 196.6-221.1 (seen once); 206.9-231.4 (seen once); 209.5-234 (seen once); 247.6-271.7 (seen once); 250.6-274.7 (seen once); 253.6-277.7 (seen once); 256.5-280.6 (seen once); 266.7-290.8 (seen once); 269.1-293.2 (seen once) |
| R13 | E1 (adult) touching E10 (vegetable) | action | 184; 191, 194; 200; 205.2; 225.8; 231; 249; 255; 261; 266.8; 287.2; 292; 299.6 | 182.6-184.3 (seen once); 189.5-195.5 (start/end rough); 198.5-218.5 (seen once); 201.1-221.1 (seen once); 211.4-231.4 (seen once); 214-234 (seen once); 247.6-271.7 (seen once); 250.6-274.7 (seen once); 253.6-277.7 (seen once); 256.5-280.6 (seen once); 266.7-290.8 (seen once); 269.1-293.2 (seen once); 298.3-300.8 (seen once) |
| R14 | E1 (adult) cutting E10 (vegetable) | action | 194; 200; 205.2; 225.8; 255; 261; 266.8; 287.2; 292 | 192.5-195.5 (seen once); 198.5-215.5 (seen once); 201.1-218.1 (seen once); 211.4-228.4 (seen once); 252-274.7 (seen once); 255-277.7 (seen once); 257.9-280.6 (seen once); 268.1-290.8 (seen once); 270.5-293.2 (seen once) |
| R15 | E12 (bowl) on E3 (countertop) | state | 299.6, 302, 307.8 | 298.3-308 (start/end rough) |
| R16 | E1 (adult) touching E12 (bowl) | action | 302; 307.8 | 300.8-304.9 (seen once); 303.7-308 (seen once) |
| R17 | E1 (adult) touching E3 (countertop) | action | 294.4 | 293.2-295.7 (seen once) |
| R18 | E1 (adult) holding E12 (bowl) | action | 297 | 295.7-298.3 (seen once) |

**Still open:** R2 0-188 s (start/end rough); R2 237-246.2 s (start/end rough); R2 294.4-307.8 s (start/end rough); R4 0-297 s (start/end rough); R5 20.6-178.4 s (start/end rough); R5 294.4-294.4 s (start/end rough); R6 20.6-20.6 s (seen once); R6 61.6-61.6 s (seen once); R6 82-82 s (seen once); R6 102.6-102.6 s (seen once); R6 123.2-123.2 s (seen once); R6 143.6-143.6 s (seen once); R6 164.2-164.2 s (seen once); R6 173-175.8 s (start/end rough); R6 181.2-181.2 s (seen once); R6 184.6-184.6 s (seen once); R6 188-188 s (seen once); R6 197-197 s (seen once); R6 237-237 s (seen once); R6 243-243 s (seen once); R6 307.8-307.8 s (seen once); R7 41-41 s (seen once); R7 61.6-61.6 s (seen once); R7 82-82 s (seen once); R7 102.6-102.6 s (seen once); R7 123.2-123.2 s (seen once); R7 143.6-143.6 s (seen once); R7 164.2-164.2 s (seen once); R7 173-178.4 s (start/end rough); R8 61.6-61.6 s (seen once); R8 82-82 s (seen once); R8 102.6-102.6 s (seen once); R8 123.2-123.2 s (seen once); R8 143.6-143.6 s (seen once); R8 164.2-164.2 s (seen once); R9 181.2-307.8 s (start/end rough); R10 178.4-307.8 s (start/end rough); R11 181.2-181.2 s (seen once); R11 184.6-184.6 s (seen once); R12 191-200 s (start/end rough); R12 205.2-205.2 s (seen once); R12 225.8-225.8 s (seen once); R12 231-231 s (seen once); R12 249-249 s (seen once); R12 255-255 s (seen once); R12 261-261 s (seen once); R12 266.8-266.8 s (seen once); R12 287.2-287.2 s (seen once); R12 292-292 s (seen once); R13 184-184 s (seen once); R13 191-194 s (start/end rough); R13 200-200 s (seen once); R13 205.2-205.2 s (seen once); R13 225.8-225.8 s (seen once); R13 231-231 s (seen once); R13 249-249 s (seen once); R13 255-255 s (seen once); R13 261-261 s (seen once); R13 266.8-266.8 s (seen once); R13 287.2-287.2 s (seen once); R13 292-292 s (seen once); R13 299.6-299.6 s (seen once); R14 194-194 s (seen once); R14 200-200 s (seen once); R14 205.2-205.2 s (seen once); R14 225.8-225.8 s (seen once); R14 255-255 s (seen once); R14 261-261 s (seen once); R14 266.8-266.8 s (seen once); R14 287.2-287.2 s (seen once); R14 292-292 s (seen once); R15 299.6-307.8 s (start/end rough); R16 302-302 s (seen once); R16 307.8-307.8 s (seen once); R17 294.4-294.4 s (seen once); R18 297-297 s (seen once)

**Budget after:** 2 look(s) and 35 frame(s) left

## Look 3 (look)

**Why this look:** Check the strong peaks at 0-42 s to resolve when E1 enters, starts holding E10, holding E11, and peeling E10.

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 0-22 | 6 | When does E1 enter, stand on E2, and start holding E10? | 0.0-22.0 s, 6 frames |
| B | 25-42 | 6 | When does E1 start holding E11 and peeling E10? | 25.0-42.0 s, 6 frames |

**Frames shown (12):** 0, 4.4, 8.8, 13.2, 17.6, 22, 25, 28.4, 31.8, 35.2, 38.6, 42 s  (reported back: 12; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 0.0 | E2 E3 E4 E5 E6 E7 E8 E9 | E4 on E3; E5 on E4; E7 over E6; E8 on E2 | - | - |
| 4.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 | E1 standing on E2; E4 on E3; E5 on E4; E7 over E6; E8 on E2 | - | - |
| 8.8 | E2 E3 E4 E5 E6 E7 E8 E9 | E4 on E3; E5 on E4; E7 over E6; E8 on E2 | - | - |
| 13.2 | E1 E2 E3 E8 | E1 standing on E2; E8 on E2 | - | - |
| 17.6 | E1 E2 E3 E8 E10 | E1 standing on E2; E8 on E2 | E1 holding E10 | - |
| 22.0 | E1 E2 E3 E4 E5 E6 E8 E10 | E1 standing on E2; E4 on E3; E5 on E4; E8 on E2 | E1 holding E10 | - |
| 25.0 | E1 E2 E3 E4 E5 E6 E7 E8 E10 | E1 standing on E2; E4 on E3; E5 on E4; E7 over E6; E8 on E2 | E1 holding E10 | - |
| 28.4 | E1 E2 E3 E4 E5 E6 E7 E10 E11 | E1 standing on E2; E4 on E3; E5 on E4; E7 over E6; E10 on E4 | E1 holding E10 | - |
| 31.8 | E1 E2 E3 E4 E5 E6 E7 E10 | E1 standing on E2; E4 on E3; E7 over E6; E10 on E4 | E1 holding E5; E1 holding E10; E1 cutting E10 | - |
| 35.2 | E1 E2 E3 E4 E5 E6 E7 E8 E10 | E1 standing on E2; E4 on E3; E7 over E6; E8 on E2; E10 on E4 | E1 holding E5 | - |
| 38.6 | E1 E2 E3 E4 E5 E6 E7 E11 | E1 standing on E2; E4 on E3; E5 on E4; E7 over E6 | E1 touching E11 | - |
| 42.0 | E1 E2 E8 E9 E10 E11 | E1 standing on E2; E8 on E2 | E1 holding E10; E1 holding E11 | - |

**Next move:** look: Use the final look to refine key open boundaries: the transition from peeling to washing and cutting (172-192 s), the mid-cutting pause (235-250 s), and the end of cutting with bowl E12 (290-308 s).

**Notebook after look 3:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E4 (board) on E3 (countertop) | state | 0, 4.4, 8.8, 20.6, 22, 25, 28.4, 31.8, 35.2, 38.6, 178.4, 181.2, 184, 184.6, 188, 191, 194, 197, 200, 205.2, 225.8, 231, 237, 243, 246.2, 249, 255, 261, 266.8, 287.2, 292, 294.4, 297, 299.6, 302, 307.8 | 0-308 (confirmed) |
| R2 | E5 (knife) on E4 (board) | state | 0, 4.4, 8.8, 20.6, 22, 25, 28.4; 38.6, 178.4, 181.2, 184, 184.6, 188; 237, 243, 246.2; 294.4, 297, 299.6, 302, 307.8 | 0-30.1 (start/end rough); 36.9-189.5 (start/end rough); 234-247.6 (start/end rough); 293.2-308 (start/end rough) |
| R3 | E7 (faucet) over E6 (sink) | state | 0, 4.4, 8.8, 20.6, 25, 28.4, 31.8, 35.2, 38.6, 178.4, 181.2, 184, 184.6, 188, 191, 194, 197, 200, 205.2, 225.8, 231, 237, 243, 246.2, 249, 255, 261, 266.8, 287.2, 292, 294.4, 297, 299.6, 302, 307.8 | 0-308 (confirmed) |
| R4 | E8 (dustbin) on E2 (floor) | state | 0, 4.4, 8.8, 13.2, 17.6, 20.6, 22, 25, 35.2, 41, 42, 61.6, 82, 102.6, 123.2, 143.6, 164.2, 173, 175.8, 178.4, 184, 294.4, 297 | 0-298.3 (start/end rough) |
| R5 | E1 (adult) standing on E2 (floor) | state | 4.4, 13.2, 17.6, 20.6, 22, 25, 28.4, 31.8, 35.2, 38.6, 41, 42, 61.6, 82, 102.6, 123.2, 143.6, 164.2, 173, 175.8, 178.4; 294.4 | 2.2-181.2 (start/end rough); 290.8-295.7 (start/end rough) |
| R6 | E1 (adult) holding E10 (vegetable) | action | 17.6, 20.6, 22, 25; 28.4; 31.8; 42; 61.6; 82; 102.6; 123.2; 143.6; 164.2; 173, 175.8; 181.2; 184.6; 188; 197; 237; 243; 307.8 | 15.4-30.1 (start/end rough); 26.7-31.8 (seen once); 30.1-33.5 (seen once); 38.6-110.2 (seen once); 48.4-120 (seen once); 58.6-130.2 (seen once); 68.9-140.5 (seen once); 79.2-150.8 (seen once); 89.4-161 (seen once); 99.7-171.3 (seen once); 104.1-177.1 (start/end rough); 179.8-182.6 (seen once); 184.3-187.8 (seen once); 186-189.5 (seen once); 195.5-198.5 (seen once); 234-241.6 (seen once); 237-244.6 (seen once); 304.9-308 (seen once) |
| R7 | E1 (adult) holding E11 (others) | action | 41, 42; 61.6; 82; 102.6; 123.2; 143.6; 164.2; 173, 175.8, 178.4 | 39.8-111.6 (start/end rough); 50.1-121.4 (seen once); 60.3-131.6 (seen once); 70.6-141.9 (seen once); 80.9-152.2 (seen once); 91.1-162.4 (seen once); 101.4-172.7 (seen once); 105.8-179.8 (start/end rough) |
| R8 | E1 (adult) peeling E10 (vegetable) | action | 61.6; 82; 102.6; 123.2; 143.6; 164.2 | 51.8-117.3 (seen once); 62-127.5 (seen once); 72.3-137.8 (seen once); 82.6-148.1 (seen once); 92.8-158.3 (seen once); 103.1-168.6 (seen once) |
| R9 | E11 (others) on E4 (board) | state | 181.2, 184, 184.6, 188, 191, 194, 197, 200, 205.2, 225.8, 231, 237, 243, 246.2, 249, 255, 261, 266.8, 287.2, 292, 294.4, 297, 299.6, 302, 307.8 | 179.8-308 (start/end rough) |
| R10 | E10 (vegetable) on E4 (board) | state | 28.4, 31.8, 35.2, 178.4, 181.2, 184, 184.6, 188, 191, 194, 197, 200, 205.2, 225.8, 231, 237, 243, 246.2, 249, 255, 261, 266.8, 287.2, 292, 294.4, 297, 299.6, 302, 307.8 | 26.7-308 (start/end rough) |
| R11 | E1 (adult) washing E10 (vegetable) | action | 181.2; 184.6 | 179.8-182.6 (seen once); 184.3-186.3 (seen once) |
| R12 | E1 (adult) holding E5 (knife) | action | 31.8; 35.2; 191, 194, 197, 200; 205.2; 225.8; 231; 249; 255; 261; 266.8; 287.2; 292 | 30.1-35.2 (seen once); 31.8-36.9 (seen once); 189.5-218.5 (start/end rough); 196.6-221.1 (seen once); 206.9-231.4 (seen once); 209.5-234 (seen once); 247.6-271.7 (seen once); 250.6-274.7 (seen once); 253.6-277.7 (seen once); 256.5-280.6 (seen once); 266.7-290.8 (seen once); 269.1-293.2 (seen once) |
| R13 | E1 (adult) touching E10 (vegetable) | action | 184; 191, 194; 200; 205.2; 225.8; 231; 249; 255; 261; 266.8; 287.2; 292; 299.6 | 182.6-184.3 (seen once); 189.5-195.5 (start/end rough); 198.5-218.5 (seen once); 201.1-221.1 (seen once); 211.4-231.4 (seen once); 214-234 (seen once); 247.6-271.7 (seen once); 250.6-274.7 (seen once); 253.6-277.7 (seen once); 256.5-280.6 (seen once); 266.7-290.8 (seen once); 269.1-293.2 (seen once); 298.3-300.8 (seen once) |
| R14 | E1 (adult) cutting E10 (vegetable) | action | 31.8; 194; 200; 205.2; 225.8; 255; 261; 266.8; 287.2; 292 | 30.1-33.5 (seen once); 192.5-195.5 (seen once); 198.5-215.5 (seen once); 201.1-218.1 (seen once); 211.4-228.4 (seen once); 252-274.7 (seen once); 255-277.7 (seen once); 257.9-280.6 (seen once); 268.1-290.8 (seen once); 270.5-293.2 (seen once) |
| R15 | E12 (bowl) on E3 (countertop) | state | 299.6, 302, 307.8 | 298.3-308 (start/end rough) |
| R16 | E1 (adult) touching E12 (bowl) | action | 302; 307.8 | 300.8-304.9 (seen once); 303.7-308 (seen once) |
| R17 | E1 (adult) touching E3 (countertop) | action | 294.4 | 293.2-295.7 (seen once) |
| R18 | E1 (adult) holding E12 (bowl) | action | 297 | 295.7-298.3 (seen once) |
| R19 | E1 (adult) touching E11 (others) | action | 38.6 | 33.5-39.8 (seen once) |

**Still open:** R2 0-28.4 s (start/end rough); R2 38.6-188 s (start/end rough); R2 237-246.2 s (start/end rough); R2 294.4-307.8 s (start/end rough); R4 0-297 s (start/end rough); R5 4.4-178.4 s (start/end rough); R5 294.4-294.4 s (start/end rough); R6 17.6-25 s (start/end rough); R6 28.4-28.4 s (seen once); R6 31.8-31.8 s (seen once); R6 42-42 s (seen once); R6 61.6-61.6 s (seen once); R6 82-82 s (seen once); R6 102.6-102.6 s (seen once); R6 123.2-123.2 s (seen once); R6 143.6-143.6 s (seen once); R6 164.2-164.2 s (seen once); R6 173-175.8 s (start/end rough); R6 181.2-181.2 s (seen once); R6 184.6-184.6 s (seen once); R6 188-188 s (seen once); R6 197-197 s (seen once); R6 237-237 s (seen once); R6 243-243 s (seen once); R6 307.8-307.8 s (seen once); R7 41-42 s (start/end rough); R7 61.6-61.6 s (seen once); R7 82-82 s (seen once); R7 102.6-102.6 s (seen once); R7 123.2-123.2 s (seen once); R7 143.6-143.6 s (seen once); R7 164.2-164.2 s (seen once); R7 173-178.4 s (start/end rough); R8 61.6-61.6 s (seen once); R8 82-82 s (seen once); R8 102.6-102.6 s (seen once); R8 123.2-123.2 s (seen once); R8 143.6-143.6 s (seen once); R8 164.2-164.2 s (seen once); R9 181.2-307.8 s (start/end rough); R10 28.4-307.8 s (start/end rough); R11 181.2-181.2 s (seen once); R11 184.6-184.6 s (seen once); R12 31.8-31.8 s (seen once); R12 35.2-35.2 s (seen once); R12 191-200 s (start/end rough); R12 205.2-205.2 s (seen once); R12 225.8-225.8 s (seen once); R12 231-231 s (seen once); R12 249-249 s (seen once); R12 255-255 s (seen once); R12 261-261 s (seen once); R12 266.8-266.8 s (seen once); R12 287.2-287.2 s (seen once); R12 292-292 s (seen once); R13 184-184 s (seen once); R13 191-194 s (start/end rough); R13 200-200 s (seen once); R13 205.2-205.2 s (seen once); R13 225.8-225.8 s (seen once); R13 231-231 s (seen once); R13 249-249 s (seen once); R13 255-255 s (seen once); R13 261-261 s (seen once); R13 266.8-266.8 s (seen once); R13 287.2-287.2 s (seen once); R13 292-292 s (seen once); R13 299.6-299.6 s (seen once); R14 31.8-31.8 s (seen once); R14 194-194 s (seen once); R14 200-200 s (seen once); R14 205.2-205.2 s (seen once); R14 225.8-225.8 s (seen once); R14 255-255 s (seen once); R14 261-261 s (seen once); R14 266.8-266.8 s (seen once); R14 287.2-287.2 s (seen once); R14 292-292 s (seen once); R15 299.6-307.8 s (start/end rough); R16 302-302 s (seen once); R16 307.8-307.8 s (seen once); R17 294.4-294.4 s (seen once); R18 297-297 s (seen once); R19 38.6-38.6 s (seen once)

**Budget after:** 1 look(s) and 23 frame(s) left

## Look 4 (look)

**Why this look:** Use the final look to refine key open boundaries: the transition from peeling to washing and cutting (172-192 s), the mid-cutting pause (235-250 s), and the end of cutting with bowl E12 (290-308 s).

| Window | Time (s) | Frames | Question | Asked for |
|---|---|---|---|---|
| A | 172-192 | 6 | When does E1 stop holding E11, wash E10, and start holding E5 and cutting E10? | 172.0-192.0 s, 6 frames |
| B | 235-250 | 5 | When does E1 hold E10, put E5 on E4, and resume holding E5 and cutting E10? | 235.0-250.0 s, 5 frames |
| C | 290-307.8 | 6 | When does E1 stop cutting E10, put E5 on E4, and interact with E12 and E10? | 290.0-308.0 s, 6 frames |

**Frames shown (17):** 172, 176, 180, 184, 188, 192, 235, 238.8, 242.4, 246.2, 250, 290, 293.6, 297.2, 300.6, 304.2, 307.8 s  (reported back: 17; reply parsed: True)

**What the agent reported for each frame:**

| t (s) | Visible | States | Actions | Unclear |
|---|---|---|---|---|
| 172.0 | E1 E2 E8 E9 E10 E11 | E8 on E2 | E1 holding E10; E1 holding E11 | - |
| 176.0 | E1 E2 E8 E9 E11 | E8 on E2; E1 standing on E2 | E1 holding E11 | - |
| 180.0 | E1 E2 E3 E4 E5 E6 E7 E10 E11 | E4 on E3; E5 on E4; E11 on E4; E10 on E4; E7 over E6 | E1 holding E10 | - |
| 184.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E4 on E3; E5 on E4; E11 on E4; E10 on E4; E7 over E6; E8 on E2 | E1 holding E10 | - |
| 188.0 | E1 E2 E3 E4 E5 E6 E7 E9 E10 E11 | E4 on E3; E5 on E4; E11 on E4; E10 on E4; E7 over E6 | E1 holding E10; E1 washing E10 | - |
| 192.0 | E1 E2 E3 E4 E5 E6 E7 E9 E10 E11 | E4 on E3; E11 on E4; E10 on E4; E7 over E6 | E1 holding E5; E1 touching E10; E1 cutting E10 | - |
| 235.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E4 on E3; E5 on E4; E11 on E4; E10 on E4; E7 over E6; E8 on E2 | E1 holding E10 | - |
| 238.8 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E4 on E3; E5 on E4; E11 on E4; E10 on E4; E7 over E6; E8 on E2 | E1 holding E10 | - |
| 242.4 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E4 on E3; E5 on E4; E11 on E4; E10 on E4; E7 over E6; E8 on E2 | E1 holding E10 | - |
| 246.2 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E4 on E3; E5 on E4; E11 on E4; E10 on E4; E7 over E6; E8 on E2 | E1 holding E10; E1 touching E10 | - |
| 250.0 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 | E4 on E3; E11 on E4; E10 on E4; E7 over E6; E8 on E2 | E1 holding E5; E1 touching E10; E1 cutting E10 | - |
| 290.0 | E1 E2 E3 E4 E5 E6 E7 E9 E10 E11 | E4 on E3; E11 on E4; E10 on E4; E7 over E6 | E1 holding E5; E1 touching E10; E1 cutting E10 | - |
| 293.6 | E1 E2 E3 E4 E5 E6 E8 E9 E10 E11 | E4 on E3; E5 on E4; E11 on E4; E10 on E4; E8 on E2; E1 standing on E2 | - | - |
| 297.2 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E4 on E3; E5 on E4; E11 on E4; E10 on E4; E7 over E6; E8 on E2 | E1 holding E12 | - |
| 300.6 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E4 on E3; E5 on E4; E11 on E4; E10 on E4; E7 over E6; E8 on E2; E12 on E3 | E1 holding E10 | - |
| 304.2 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E4 on E3; E5 on E4; E11 on E4; E10 on E4; E7 over E6; E8 on E2; E12 on E3 | E1 holding E10; E1 touching E10 | - |
| 307.8 | E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 | E4 on E3; E5 on E4; E11 on E4; E10 on E4; E7 over E6; E8 on E2; E12 on E3 | E1 holding E10; E1 touching E12 | - |

**Next move:** answer: All looks are spent and the key transitions in the video have been observed.

**Notebook after look 4:**

| ID | Relation | Kind | Frames where seen | Pieces: span (status) |
|---|---|---|---|---|
| R1 | E4 (board) on E3 (countertop) | state | 0, 4.4, 8.8, 20.6, 22, 25, 28.4, 31.8, 35.2, 38.6, 178.4, 180, 181.2, 184, 184.6, 188, 191, 192, 194, 197, 200, 205.2, 225.8, 231, 235, 237, 238.8, 242.4, 243, 246.2, 249, 250, 255, 261, 266.8, 287.2, 290, 292, 293.6, 294.4, 297, 297.2, 299.6, 300.6, 302, 304.2, 307.8 | 0-308 (confirmed) |
| R2 | E5 (knife) on E4 (board) | state | 0, 4.4, 8.8, 20.6, 22, 25, 28.4; 38.6, 178.4, 180, 181.2, 184, 184.6, 188; 235, 237, 238.8, 242.4, 243, 246.2; 293.6, 294.4, 297, 297.2, 299.6, 300.6, 302, 304.2, 307.8 | 0-30.1 (start/end rough); 36.9-189.5 (start/end rough); 233-247.6 (start/end rough); 292.8-308 (confirmed) |
| R3 | E7 (faucet) over E6 (sink) | state | 0, 4.4, 8.8, 20.6, 25, 28.4, 31.8, 35.2, 38.6, 178.4, 180, 181.2, 184, 184.6, 188, 191, 192, 194, 197, 200, 205.2, 225.8, 231, 235, 237, 238.8, 242.4, 243, 246.2, 249, 250, 255, 261, 266.8, 287.2, 290, 292, 294.4, 297, 297.2, 299.6, 300.6, 302, 304.2, 307.8 | 0-308 (confirmed) |
| R4 | E8 (dustbin) on E2 (floor) | state | 0, 4.4, 8.8, 13.2, 17.6, 20.6, 22, 25, 35.2, 41, 42, 61.6, 82, 102.6, 123.2, 143.6, 164.2, 172, 173, 175.8, 176, 178.4, 184, 235, 238.8, 242.4, 246.2, 250, 293.6, 294.4, 297, 297.2, 300.6, 304.2, 307.8 | 0-308 (confirmed) |
| R5 | E1 (adult) standing on E2 (floor) | state | 4.4, 13.2, 17.6, 20.6, 22, 25, 28.4, 31.8, 35.2, 38.6, 41, 42, 61.6, 82, 102.6, 123.2, 143.6, 164.2; 173, 175.8, 176, 178.4; 293.6, 294.4 | 2.2-168.1 (start/end rough); 172.5-179.2 (confirmed); 291.8-295.7 (start/end rough) |
| R6 | E1 (adult) holding E10 (vegetable) | action | 17.6, 20.6, 22, 25; 28.4; 31.8; 42; 61.6; 82; 102.6; 123.2; 143.6; 164.2; 172, 173, 175.8; 180, 181.2, 184, 184.6; 188; 197; 235, 237, 238.8; 242.4, 243; 246.2; 300.6; 304.2; 307.8 | 15.4-30.1 (start/end rough); 26.7-31.8 (seen once); 30.1-33.5 (seen once); 38.6-110.2 (seen once); 48.4-120 (seen once); 58.6-130.2 (seen once); 68.9-140.5 (seen once); 79.2-150.8 (seen once); 89.4-161 (seen once); 99.7-171.3 (seen once); 103.6-177.1 (start/end rough); 179.2-187.8 (start/end rough); 183.2-189.5 (seen once); 195.5-198.5 (seen once); 233-243.9 (start/end rough); 236.7-246 (start/end rough); 238.6-247.6 (seen once); 300.1-301.3 (seen once); 303.1-306 (seen once); 304.9-308 (seen once) |
| R7 | E1 (adult) holding E11 (others) | action | 41, 42; 61.6; 82; 102.6; 123.2; 143.6; 164.2; 172, 173, 175.8, 176, 178.4 | 39.8-111 (start/end rough); 50.1-120.8 (seen once); 60.3-131 (seen once); 70.6-141.3 (seen once); 80.9-151.6 (seen once); 91.1-161.8 (seen once); 101.4-172.1 (seen once); 105.3-179.2 (start/end rough) |
| R8 | E1 (adult) peeling E10 (vegetable) | action | 61.6; 82; 102.6; 123.2; 143.6; 164.2 | 51.8-116.8 (seen once); 62-127 (seen once); 72.3-137.3 (seen once); 82.6-147.6 (seen once); 92.8-157.8 (seen once); 103.1-168.1 (seen once) |
| R9 | E11 (others) on E4 (board) | state | 180, 181.2, 184, 184.6, 188, 191, 192, 194, 197, 200, 205.2, 225.8, 231, 235, 237, 238.8, 242.4, 243, 246.2, 249, 250, 255, 261, 266.8, 287.2, 290, 292, 293.6, 294.4, 297, 297.2, 299.6, 300.6, 302, 304.2, 307.8 | 179.2-308 (confirmed) |
| R10 | E10 (vegetable) on E4 (board) | state | 28.4, 31.8, 35.2, 178.4, 180, 181.2, 184, 184.6, 188, 191, 192, 194, 197, 200, 205.2, 225.8, 231, 235, 237, 238.8, 242.4, 243, 246.2, 249, 250, 255, 261, 266.8, 287.2, 290, 292, 293.6, 294.4, 297, 297.2, 299.6, 300.6, 302, 304.2, 307.8 | 26.7-308 (start/end rough) |
| R11 | E1 (adult) washing E10 (vegetable) | action | 181.2; 184.6; 188 | 180.6-182.6 (seen once); 184.3-187.8 (seen once); 186-189.5 (seen once) |
| R12 | E1 (adult) holding E5 (knife) | action | 31.8; 35.2; 191, 192, 194, 197, 200; 205.2; 225.8; 231; 249, 250; 255; 261; 266.8; 287.2, 290, 292 | 30.1-35.2 (seen once); 31.8-36.9 (seen once); 189.5-217.5 (start/end rough); 196.6-220.1 (seen once); 206.9-230.4 (seen once); 209.5-233 (seen once); 247.6-271.8 (start/end rough); 250.6-274.3 (seen once); 253.6-277.3 (seen once); 256.5-280.2 (seen once); 266.7-292.8 (start/end rough) |
| R13 | E1 (adult) touching E10 (vegetable) | action | 184; 191, 192, 194; 200; 205.2; 225.8; 231; 246.2, 249, 250; 255; 261; 266.8; 287.2, 290, 292; 299.6; 304.2 | 182.6-184.3 (seen once); 189.5-195.5 (start/end rough); 198.5-217.5 (seen once); 201.1-220.1 (seen once); 211.4-230.4 (seen once); 214-233 (seen once); 244.6-271.8 (start/end rough); 249-274.3 (seen once); 252-277.3 (seen once); 254.9-280.2 (seen once); 265.1-292.8 (start/end rough); 298.4-300.1 (seen once); 303.1-306 (seen once) |
| R14 | E1 (adult) cutting E10 (vegetable) | action | 31.8; 192, 194; 200; 205.2; 225.8; 250; 255; 261; 266.8; 287.2, 290, 292 | 30.1-33.5 (seen once); 191.5-195.5 (start/end rough); 198.5-215.5 (seen once); 201.1-218.1 (seen once); 211.4-228.4 (seen once); 249.5-271.8 (seen once); 252-274.3 (seen once); 255-277.3 (seen once); 257.9-280.2 (seen once); 268.1-292.8 (start/end rough) |
| R15 | E12 (bowl) on E3 (countertop) | state | 299.6, 300.6, 302, 304.2, 307.8 | 298.4-308 (start/end rough) |
| R16 | E1 (adult) touching E12 (bowl) | action | 302; 307.8 | 301.3-303.1 (seen once); 306-308 (seen once) |
| R17 | E1 (adult) touching E3 (countertop) | action | 294.4 | 294-295.7 (seen once) |
| R18 | E1 (adult) holding E12 (bowl) | action | 297, 297.2 | 295.7-298.4 (start/end rough) |
| R19 | E1 (adult) touching E11 (others) | action | 38.6 | 33.5-39.8 (seen once) |

**Still open:** R2 0-28.4 s (start/end rough); R2 38.6-188 s (start/end rough); R2 235-246.2 s (start/end rough); R5 4.4-164.2 s (start/end rough); R5 293.6-294.4 s (start/end rough); R6 17.6-25 s (start/end rough); R6 28.4-28.4 s (seen once); R6 31.8-31.8 s (seen once); R6 42-42 s (seen once); R6 61.6-61.6 s (seen once); R6 82-82 s (seen once); R6 102.6-102.6 s (seen once); R6 123.2-123.2 s (seen once); R6 143.6-143.6 s (seen once); R6 164.2-164.2 s (seen once); R6 172-175.8 s (start/end rough); R6 180-184.6 s (start/end rough); R6 188-188 s (seen once); R6 197-197 s (seen once); R6 235-238.8 s (start/end rough); R6 242.4-243 s (start/end rough); R6 246.2-246.2 s (seen once); R6 300.6-300.6 s (seen once); R6 304.2-304.2 s (seen once); R6 307.8-307.8 s (seen once); R7 41-42 s (start/end rough); R7 61.6-61.6 s (seen once); R7 82-82 s (seen once); R7 102.6-102.6 s (seen once); R7 123.2-123.2 s (seen once); R7 143.6-143.6 s (seen once); R7 164.2-164.2 s (seen once); R7 172-178.4 s (start/end rough); R8 61.6-61.6 s (seen once); R8 82-82 s (seen once); R8 102.6-102.6 s (seen once); R8 123.2-123.2 s (seen once); R8 143.6-143.6 s (seen once); R8 164.2-164.2 s (seen once); R10 28.4-307.8 s (start/end rough); R11 181.2-181.2 s (seen once); R11 184.6-184.6 s (seen once); R11 188-188 s (seen once); R12 31.8-31.8 s (seen once); R12 35.2-35.2 s (seen once); R12 191-200 s (start/end rough); R12 205.2-205.2 s (seen once); R12 225.8-225.8 s (seen once); R12 231-231 s (seen once); R12 249-250 s (start/end rough); R12 255-255 s (seen once); R12 261-261 s (seen once); R12 266.8-266.8 s (seen once); R12 287.2-292 s (start/end rough); R13 184-184 s (seen once); R13 191-194 s (start/end rough); R13 200-200 s (seen once); R13 205.2-205.2 s (seen once); R13 225.8-225.8 s (seen once); R13 231-231 s (seen once); R13 246.2-250 s (start/end rough); R13 255-255 s (seen once); R13 261-261 s (seen once); R13 266.8-266.8 s (seen once); R13 287.2-292 s (start/end rough); R13 299.6-299.6 s (seen once); R13 304.2-304.2 s (seen once); R14 31.8-31.8 s (seen once); R14 192-194 s (start/end rough); R14 200-200 s (seen once); R14 205.2-205.2 s (seen once); R14 225.8-225.8 s (seen once); R14 250-250 s (seen once); R14 255-255 s (seen once); R14 261-261 s (seen once); R14 266.8-266.8 s (seen once); R14 287.2-292 s (start/end rough); R15 299.6-307.8 s (start/end rough); R16 302-302 s (seen once); R16 307.8-307.8 s (seen once); R17 294.4-294.4 s (seen once); R18 297-297.2 s (start/end rough); R19 38.6-38.6 s (seen once)

**Budget after:** 0 look(s) and 6 frame(s) left

## The code builds the scene graph (rules 1-3)

| Relation | Time spans (s) |
|---|---|
| board **on** countertop | 0-308 |
| knife **on** board | 0-30.1, 36.9-189.5, 233-247.6, 292.8-308 |
| faucet **over** sink | 0-308 |
| dustbin **on** floor | 0-308 |
| adult **standing on** floor | 2.2-168.1, 172.5-179.2, 291.8-295.7 |
| adult **holding** vegetable | 15.4-33.5, 38.6-177.1, 179.2-189.5, 195.5-198.5, 233-247.6, 300.1-301.3, 303.1-308 |
| adult **holding** others | 39.8-179.2 |
| adult **peeling** vegetable | 51.8-168.1 |
| others **on** board | 179.2-308 |
| vegetable **on** board | 26.7-308 |
| adult **washing** vegetable | 180.6-182.6, 184.3-189.5 |
| adult **holding** knife | 30.1-36.9, 189.5-233, 247.6-292.8 |
| adult **touching** vegetable | 182.6-184.3, 189.5-195.5, 198.5-233, 244.6-292.8, 298.4-300.1, 303.1-306 |
| adult **cutting** vegetable | 30.1-33.5, 191.5-195.5, 198.5-228.4, 249.5-292.8 |
| bowl **on** countertop | 298.4-308 |
| adult **touching** bowl | 301.3-303.1, 306-308 |
| adult **touching** countertop | 294-295.7 |
| adult **holding** bowl | 295.7-298.4 |
| adult **touching** others | 33.5-39.8 |

## Score against the human labels (tIoU 0.5, lenient words from the judge)

| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |
|---|---|---|---|---|---|---|---|---|
| adult **on** floor | 0-307.8 | adult **standing on** floor | 2.2-168.1, 172.5-179.2, 291.8-295.7 | same | close | same | 0.57 | yes |
| paper **on** countertop | 0-19.2 | (nothing close) |  |  |  |  |  | no |
| bag **on** countertop | 0-19.2 | (nothing close) |  |  |  |  |  | no |
| adult **holding** vegetable | 17.6-293.6 | adult **holding** vegetable | 15.4-33.5, 38.6-177.1, 179.2-189.5, 195.5-198.5, 233-247.6, 300.1-301.3, 303.1-308 | same | same | same | 0.64 | yes |
| adult **cutting** vegetable | 29.6-37, 191-293 | adult **touching** vegetable | 182.6-184.3, 189.5-195.5, 198.5-233, 244.6-292.8, 298.4-300.1, 303.1-306 | same | close | same | 0.74 | yes |
| adult **holding** others | 38.4-163.2 | adult **holding** others | 39.8-179.2 | same | same | same | 0.88 | yes |
| dustbin **on** floor | 0-307.8 | dustbin **on** floor | 0-308 | same | same | same | 1.00 | yes |
| board **on** table | 0-307.8 | board **on** countertop | 0-308 | same | same | close | 1.00 | yes |
| knife **on** board | 0-29.8, 37.6-191.2 | knife **on** board | 0-30.1, 36.9-189.5, 233-247.6, 292.8-308 | same | same | same | 0.85 | yes |
| board **in front of** wall | 0-307.8 | (nothing close) |  |  |  |  |  | no |
| vegetable **on** plate | 301.2-307.8 | vegetable **on** board | 26.7-308 | same | same | close | 0.02 | no |
| sink **on** table | 0-307.8 | faucet **over** sink | 0-308 | close | close | different | 1.00 | no |
| faucet **on** sink | 0-307.8 | faucet **over** sink | 0-308 | same | close | same | 1.00 | yes |
| board **in front of** board | 19.6-307.8 | board **on** countertop | 0-308 | same | different | close | 0.94 | no |
| dustbin **in front of** adult | 41.6-131.4, 137-176 | (nothing close) |  |  |  |  |  | no |

**Right: 8 of 15.** Written but matching no human relation (11): adult peeling vegetable (51.8-168.1); others on board (179.2-308); vegetable on board (26.7-308); adult washing vegetable (180.6-182.6, 184.3-189.5); adult holding knife (30.1-36.9, 189.5-233, 247.6-292.8); adult cutting vegetable (30.1-33.5, 191.5-195.5, 198.5-228.4, 249.5-292.8); bowl on countertop (298.4-308); adult touching bowl (301.3-303.1, 306-308); adult touching countertop (294-295.7); adult holding bowl (295.7-298.4); adult touching others (33.5-39.8)
