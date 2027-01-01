| run | videos | action_P@0.5 | action_R@0.5 | action_F1@0.5 | action_F1_diff | spatial_R@0.5 | spatial_R_diff | spatial_P@0.5 | F1 | F1_diff | flips | wrong_guesses | wrong_guesses_diff | written | lenient_R@0.5 | lenient_diff | strict_R@0.5 | strict_diff | lenient_precision | precision_diff_lenient | strict_precision | precision_diff_strict | model_calls | extra_calls | frames | focus | focus_checks | seen_removed | decision | why |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 80 | 28.0 | 20.4 | 23.6 |  | 32.8 |  | 11.0 | 20.4 |  |  | 15.4 |  | 18.8 | 27.8 |  | 19.0 |  | 17.1 |  | 11.7 |  | 8.64 |  | 26.1 | 0.06 | 0.0 | 1.0 | reference |  |
| s7_dino8 | 80 | 20.2 | 17.3 | 18.6 | -5.0 [-8.2, -1.8] | 26.5 | -6.3 [-11.0, -1.5] | 8.0 | 16.2 | -4.2 [-6.3, -2.1] | +41 / -80 (p=0.0005) | 18.1 | +2.8 [+1.3, +4.3] | 20.9 | 23.9 | -3.9 [-6.8, -1.2] | 17.2 | -1.7 [-4.5, +1.0] | 13.0 | -4.2 [-6.4, -2.2] | 9.0 | -2.7 [-4.5, -0.9] | 8.93 | 0.29 | 27.7 | 0.04 | 0.0 | 1.0 | DROP | action F1 interval not above 0; flips not beyond luck; spatial recall lower |

Diffs are paired over the same videos, 95% bootstrap interval. KEEP (rule v5) = action F1 @0.5 up with its interval above 0, more relations became right than wrong beyond luck (p < 0.05), spatial recall @0.5 not lower, at most +2 calls per video, or >= 1 point per extra call.

Action / spatial split at every tIoU (lenient labels, totals over the videos):

| run | action P/R/F1 @0.1 | action P/R/F1 @0.3 | action P/R/F1 @0.5 | spatial R (P) @0.1 | spatial R (P) @0.3 | spatial R (P) @0.5 |
|---|---|---|---|---|---|---|
| base | 47.5/34.5/40.0 | 40.9/29.7/34.4 | 28.0/20.4/23.6 | 50.1 (17.0) | 41.6 (14.1) | 32.8 (11.0) |
| s7_dino8 | 41.0/35.6/38.1 | 30.8/26.6/28.5 | 20.2/17.3/18.6 | 48.7 (15.1) | 38.5 (11.8) | 26.5 (8.0) |
