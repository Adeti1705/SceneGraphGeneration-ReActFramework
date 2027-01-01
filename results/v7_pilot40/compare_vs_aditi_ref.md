| run | videos | action_P@0.5 | action_R@0.5 | action_F1@0.5 | action_F1_diff | spatial_R@0.5 | spatial_R_diff | spatial_P@0.5 | F1 | F1_diff | flips | wrong_guesses | wrong_guesses_diff | written | lenient_R@0.5 | lenient_diff | strict_R@0.5 | strict_diff | lenient_precision | precision_diff_lenient | strict_precision | precision_diff_strict | model_calls | extra_calls | frames | focus | focus_checks | seen_removed | decision | why |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 40 | 22.8 | 19.9 | 21.2 |  | 35.8 |  | 9.7 | 19.7 |  |  | 19.1 |  | 22.8 | 29.5 |  | 20.4 |  | 15.2 |  | 10.1 |  | 13.32 |  | 27.85 | 0.05 | 0.0 | 0.0 | reference |  |
| ref2 | 40 | 24.9 | 21.5 | 23.1 | +1.9 [-1.7, +5.2] | 36.4 | +0.6 [-4.8, +6.7] | 9.9 | 20.3 | +0.7 [-1.5, +2.9] | +38 / -28 (p=0.27) | 19.0 | -0.1 [-1.8, +1.9] | 22.9 | 29.7 | +0.2 [-3.8, +4.2] | 20.2 | -0.3 [-4.3, +3.5] | 16.2 | +0.9 [-0.7, +2.6] | 10.6 | +0.6 [-1.0, +2.1] | 13.18 | -0.14 | 27.5 | 0.07 | 0.0 | 0.0 | DROP | action F1 interval not above 0; flips not beyond luck |
| base | 40 | 24.1 | 17.5 | 20.3 | -1.0 [-4.8, +2.9] | 33.5 | -2.3 [-6.8, +2.0] | 10.8 | 19.9 | +0.3 [-2.0, +2.6] | +19 / -30 (p=0.15) | 16.1 | -3.0 [-5.0, -1.0] | 19.4 | 26.9 | -2.6 [-5.7, +0.5] | 18.7 | -1.8 [-5.1, +1.4] | 16.8 | +1.6 [-0.7, +4.2] | 11.3 | +1.2 [-0.7, +3.3] | 8.75 | -4.57 | 26.75 | 0.07 | 0.0 | 1.12 | DROP | action F1 interval not above 0; flips not beyond luck |
| v7 | 40 | 25.2 | 32.3 | 28.3 | +7.1 [+2.5, +11.6] | 37.5 | +1.7 [-3.9, +7.2] | 17.5 | 29.0 | +9.3 [+6.5, +12.1] | +67 / -25 (p=1.4e-05) | 14.4 | -4.7 [-6.7, -2.5] | 19.1 | 36.4 | +6.9 [+2.7, +11.3] | 27.0 | +6.5 [+2.5, +10.7] | 25.2 | +9.9 [+7.3, +12.6] | 18.7 | +8.6 [+5.9, +11.3] | 2.83 | -10.49 | 38.08 | 0.0 | 0.0 | 0.0 | KEEP |  |

Diffs are paired over the same videos, 95% bootstrap interval. KEEP (rule v5) = action F1 @0.5 up with its interval above 0, more relations became right than wrong beyond luck (p < 0.05), spatial recall @0.5 not lower, at most +2 calls per video, or >= 1 point per extra call.

Action / spatial split at every tIoU (lenient labels, totals over the videos):

| run | action P/R/F1 @0.1 | action P/R/F1 @0.3 | action P/R/F1 @0.5 | spatial R (P) @0.1 | spatial R (P) @0.3 | spatial R (P) @0.5 |
|---|---|---|---|---|---|---|
| ref | 43.7/38.0/40.7 | 34.6/30.0/32.1 | 22.8/19.9/21.2 | 54.5 (14.9) | 46.0 (12.5) | 35.8 (9.7) |
| ref2 | 47.0/42.8/44.8 | 37.3/33.7/35.4 | 24.9/21.5/23.1 | 54.0 (15.8) | 46.0 (13.2) | 36.4 (9.9) |
| base | 43.8/32.0/37.0 | 37.9/27.6/32.0 | 24.1/17.5/20.3 | 48.9 (16.1) | 44.9 (14.7) | 33.5 (10.8) |
| v7 | 46.0/58.2/51.4 | 36.2/45.5/40.3 | 25.2/32.3/28.3 | 47.7 (22.2) | 43.2 (19.7) | 37.5 (17.5) |
