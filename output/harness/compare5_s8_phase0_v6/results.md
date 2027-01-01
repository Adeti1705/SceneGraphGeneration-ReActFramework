| run | videos | action_P@0.5 | action_R@0.5 | action_F1@0.5 | action_F1_diff | spatial_R@0.5 | spatial_R_diff | spatial_P@0.5 | F1 | F1_diff | flips | wrong_guesses | wrong_guesses_diff | written | lenient_R@0.5 | lenient_diff | strict_R@0.5 | strict_diff | lenient_precision | precision_diff_lenient | strict_precision | precision_diff_strict | model_calls | extra_calls | frames | focus | focus_checks | seen_removed | decision | why |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 80 | 28.0 | 20.4 | 23.6 |  | 32.8 |  | 11.0 | 20.4 |  |  | 15.4 |  | 18.8 | 27.8 |  | 19.0 |  | 17.1 |  | 11.7 |  | 8.64 |  | 26.1 | 0.06 | 0.0 | 1.0 | reference |  |
| s8_phase0_v6 | 80 | 15.8 | 7.8 | 10.4 | -13.2 [-18.0, -8.5] | 18.2 | -14.5 [-21.7, -8.0] | 6.1 | 10.1 | -10.3 [-13.4, -7.3] | +31 / -165 (p=2.8e-23) | 15.7 | +0.3 [-1.5, +2.1] | 17.2 | 13.8 | -14.0 [-18.2, -9.9] | 7.4 | -11.6 [-15.0, -8.3] | 8.9 | -8.3 [-11.3, -5.3] | 4.8 | -6.9 [-9.2, -4.7] | 10.28 | 1.64 | 31.62 | 0.12 | 0.0 | 6.01 | DROP | action F1 interval not above 0; flips not beyond luck; spatial recall lower |
| s8_phase0_v6_noseen | 80 | 9.1 | 8.6 | 8.9 | -14.7 [-19.3, -10.5] | 20.5 | -12.3 [-18.5, -6.3] | 5.7 | 9.8 | -10.6 [-13.4, -7.9] | +34 / -152 (p=5.2e-19) | 21.5 | +6.2 [+4.7, +7.7] | 23.2 | 15.3 | -12.5 [-16.5, -8.6] | 12.9 | -6.1 [-8.8, -3.4] | 7.6 | -9.6 [-12.2, -7.1] | 6.3 | -5.3 [-7.3, -3.6] | 10.28 | 1.64 | 31.62 | 0.12 | 0.0 | 0.0 | DROP | action F1 interval not above 0; flips not beyond luck; spatial recall lower |

Diffs are paired over the same videos, 95% bootstrap interval. KEEP (rule v5) = action F1 @0.5 up with its interval above 0, more relations became right than wrong beyond luck (p < 0.05), spatial recall @0.5 not lower, at most +2 calls per video, or >= 1 point per extra call.

Action / spatial split at every tIoU (lenient labels, totals over the videos):

| run | action P/R/F1 @0.1 | action P/R/F1 @0.3 | action P/R/F1 @0.5 | spatial R (P) @0.1 | spatial R (P) @0.3 | spatial R (P) @0.5 |
|---|---|---|---|---|---|---|
| base | 47.5/34.5/40.0 | 40.9/29.7/34.4 | 28.0/20.4/23.6 | 50.1 (17.0) | 41.6 (14.1) | 32.8 (11.0) |
| s8_phase0_v6 | 39.8/18.0/24.7 | 29.7/13.8/18.9 | 15.8/7.8/10.4 | 33.9 (10.7) | 25.9 (8.4) | 18.2 (6.1) |
| s8_phase0_v6_noseen | 22.0/19.2/20.5 | 16.6/14.9/15.7 | 9.1/8.6/8.9 | 37.3 (9.8) | 28.2 (7.6) | 20.5 (5.7) |
