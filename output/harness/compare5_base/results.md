| run | videos | action_P@0.5 | action_R@0.5 | action_F1@0.5 | action_F1_diff | spatial_R@0.5 | spatial_R_diff | spatial_P@0.5 | F1 | F1_diff | flips | wrong_guesses | wrong_guesses_diff | written | lenient_R@0.5 | lenient_diff | strict_R@0.5 | strict_diff | lenient_precision | precision_diff_lenient | strict_precision | precision_diff_strict | model_calls | extra_calls | frames | focus | focus_checks | seen_removed | decision | why |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 80 | 26.6 | 24.0 | 25.3 |  | 34.2 |  | 9.9 | 20.6 |  |  | 18.4 |  | 22.1 | 31.0 |  | 20.6 |  | 16.3 |  | 10.4 |  | 13.25 |  | 27.68 | 0.05 | 0.0 | 0.0 | reference |  |
| ref2 | 80 | 25.5 | 23.1 | 24.3 | -1.0 [-3.6, +1.7] | 33.9 | -0.3 [-4.4, +3.9] | 9.3 | 19.6 | -1.0 [-2.8, +0.8] | +62 / -61 (p=1) | 19.2 | +0.8 [-0.7, +2.4] | 22.9 | 29.1 | -1.9 [-4.9, +1.1] | 19.6 | -1.0 [-3.8, +1.7] | 15.6 | -0.7 [-2.3, +0.8] | 10.3 | -0.1 [-1.4, +1.2] | 13.4 | 0.15 | 28.15 | 0.07 | 0.0 | 0.0 | DROP | action F1 interval not above 0; flips not beyond luck |
| ref_seen | 80 | 27.1 | 23.5 | 25.2 | -0.1 [-0.6, +0.4] | 33.9 | -0.3 [-1.0, +0.0] | 10.2 | 20.8 | +0.2 [-0.1, +0.5] | +0 / -4 (p=0.12) | 17.5 | -0.9 [-1.4, -0.6] | 21.2 | 30.3 | -0.7 [-1.5, -0.1] | 20.1 | -0.5 [-1.3, +0.0] | 16.9 | +0.6 [+0.3, +1.0] | 10.8 | +0.4 [-0.0, +0.8] | 13.25 | 0.0 | 27.68 | 0.05 | 0.0 | 0.97 | DROP | action F1 interval not above 0; flips not beyond luck |
| noseen | 80 | 27.2 | 20.6 | 23.4 | -1.8 [-5.4, +1.7] | 33.0 | -1.1 [-5.1, +2.4] | 10.5 | 19.9 | -0.7 [-2.6, +1.2] | +44 / -67 (p=0.036) | 16.4 | -2.1 [-3.5, -0.7] | 19.8 | 28.3 | -2.7 [-5.5, -0.1] | 19.1 | -1.5 [-4.1, +1.0] | 16.3 | -0.0 [-1.8, +1.9] | 10.9 | +0.5 [-0.8, +2.0] | 8.64 | -4.61 | 26.1 | 0.06 | 0.0 | 0.0 | DROP | action F1 interval not above 0; flips not beyond luck |
| base | 80 | 28.0 | 20.4 | 23.6 | -1.7 [-5.1, +1.9] | 32.8 | -1.4 [-5.3, +2.1] | 11.0 | 20.4 | -0.2 [-2.1, +1.6] | +43 / -68 (p=0.022) | 15.4 | -3.0 [-4.5, -1.6] | 18.8 | 27.8 | -3.2 [-5.8, -0.6] | 19.0 | -1.6 [-4.2, +0.8] | 17.1 | +0.8 [-1.0, +2.7] | 11.7 | +1.3 [-0.2, +2.8] | 8.64 | -4.61 | 26.1 | 0.06 | 0.0 | 1.0 | DROP | action F1 interval not above 0; flips not beyond luck |

Diffs are paired over the same videos, 95% bootstrap interval. KEEP (rule v5) = action F1 @0.5 up with its interval above 0, more relations became right than wrong beyond luck (p < 0.05), spatial recall @0.5 not lower, at most +2 calls per video, or >= 1 point per extra call.

Action / spatial split at every tIoU (lenient labels, totals over the videos):

| run | action P/R/F1 @0.1 | action P/R/F1 @0.3 | action P/R/F1 @0.5 | spatial R (P) @0.1 | spatial R (P) @0.3 | spatial R (P) @0.5 |
|---|---|---|---|---|---|---|
| ref | 44.7/40.6/42.6 | 36.4/32.8/34.5 | 26.6/24.0/25.3 | 52.4 (15.3) | 43.3 (12.5) | 34.2 (9.9) |
| ref2 | 46.8/43.7/45.2 | 37.0/34.7/35.8 | 25.5/23.1/24.3 | 52.7 (15.1) | 44.2 (12.7) | 33.9 (9.3) |
| ref_seen | 45.3/39.4/42.2 | 37.3/32.1/34.5 | 27.1/23.5/25.2 | 52.1 (15.9) | 43.0 (13.0) | 33.9 (10.2) |
| noseen | 45.9/34.7/39.5 | 39.6/29.9/34.0 | 27.2/20.6/23.4 | 50.7 (16.3) | 41.9 (13.4) | 33.0 (10.5) |
| base | 47.5/34.5/40.0 | 40.9/29.7/34.4 | 28.0/20.4/23.6 | 50.1 (17.0) | 41.6 (14.1) | 32.8 (11.0) |
