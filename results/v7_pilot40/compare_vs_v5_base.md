| run | videos | action_P@0.5 | action_R@0.5 | action_F1@0.5 | action_F1_diff | spatial_R@0.5 | spatial_R_diff | spatial_P@0.5 | F1 | F1_diff | flips | wrong_guesses | wrong_guesses_diff | written | lenient_R@0.5 | lenient_diff | strict_R@0.5 | strict_diff | lenient_precision | precision_diff_lenient | strict_precision | precision_diff_strict | model_calls | extra_calls | frames | focus | focus_checks | seen_removed | decision | why |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 40 | 24.1 | 17.5 | 20.3 |  | 33.5 |  | 10.8 | 19.9 |  |  | 16.1 |  | 19.4 | 26.9 |  | 18.7 |  | 16.8 |  | 11.3 |  | 8.75 |  | 26.75 | 0.07 | 0.0 | 1.12 | reference |  |
| v7 | 40 | 25.2 | 32.3 | 28.3 | +8.0 [+2.1, +13.6] | 37.5 | +4.0 [-1.8, +10.3] | 17.5 | 29.0 | +9.1 [+5.4, +12.6] | +76 / -23 (p=8.5e-08) | 14.4 | -1.6 [-4.2, +1.0] | 19.1 | 36.4 | +9.5 [+5.0, +14.2] | 27.0 | +8.3 [+4.3, +12.3] | 25.2 | +8.3 [+4.6, +11.9] | 18.7 | +7.4 [+4.6, +10.1] | 2.83 | -5.92 | 38.08 | 0.0 | 0.0 | 0.0 | KEEP |  |

Diffs are paired over the same videos, 95% bootstrap interval. KEEP (rule v5) = action F1 @0.5 up with its interval above 0, more relations became right than wrong beyond luck (p < 0.05), spatial recall @0.5 not lower, at most +2 calls per video, or >= 1 point per extra call.

Action / spatial split at every tIoU (lenient labels, totals over the videos):

| run | action P/R/F1 @0.1 | action P/R/F1 @0.3 | action P/R/F1 @0.5 | spatial R (P) @0.1 | spatial R (P) @0.3 | spatial R (P) @0.5 |
|---|---|---|---|---|---|---|
| base | 43.8/32.0/37.0 | 37.9/27.6/32.0 | 24.1/17.5/20.3 | 48.9 (16.1) | 44.9 (14.7) | 33.5 (10.8) |
| v7 | 46.0/58.2/51.4 | 36.2/45.5/40.3 | 25.2/32.3/28.3 | 47.7 (22.2) | 43.2 (19.7) | 37.5 (17.5) |
