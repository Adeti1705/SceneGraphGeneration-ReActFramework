| run | videos | strict_R@0.5 | lenient_R@0.5 | strict_precision | lenient_precision | lenient_diff | strict_diff | precision_diff_strict | precision_diff_lenient | model_calls | extra_calls | frames | focus | focus_checks | guard_removed | spatial_dropped | decision | why |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 80 | 22.3 | 31.3 | 16.0 | 22.2 |  |  |  |  | 8.43 |  | 23.4 | 0.06 | 0.0 | 0.0 | 0.0 | reference |  |
| s1_static | 80 | 23.0 | 32.8 | 16.2 | 23.3 | +1.5 [-0.7, +3.6] | +0.7 [-1.1, +2.3] | +0.3 [-1.2, +1.5] | +1.2 [-0.6, +2.8] | 8.43 | 0.0 | 23.4 | 0.06 | 0.0 | 0.0 | 0.0 | DROP | lenient interval not above 0 |
| s2_spatial3 | 80 | 20.3 | 27.1 | 23.6 | 31.0 | -4.1 [-5.8, -2.6] | -2.0 [-3.2, -1.0] | +7.6 [+5.7, +9.8] | +8.8 [+6.6, +11.1] | 8.43 | 0.0 | 23.4 | 0.06 | 0.0 | 0.0 | 6.17 | DROP | lenient interval not above 0; strict recall lower |
| s3_guard | 80 | 20.2 | 30.9 | 15.7 | 23.7 | -0.4 [-3.0, +2.2] | -2.1 [-4.4, +0.1] | -0.3 [-2.2, +1.9] | +1.5 [-0.7, +3.7] | 8.55 | 0.12 | 23.9 | 0.06 | 0.0 | 2.46 | 0.0 | DROP | lenient interval not above 0 |

Diffs are paired over the same videos, 95% bootstrap interval. KEEP = lenient interval above 0, strict recall and precision not significantly lower, at most +2 calls per video, or >= 1 lenient point per extra call.
