| run | videos | strict_R@0.5 | lenient_R@0.5 | strict_precision | lenient_precision | lenient_diff | strict_diff | precision_diff_strict | precision_diff_lenient | model_calls | extra_calls | frames | focus | focus_checks | guard_removed | spatial_dropped | decision | why |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 80 | 20.6 | 31.0 | 10.4 | 16.3 |  |  |  |  | 13.25 |  | 27.68 | 0.05 | 0.0 | 0.0 | 0.0 | reference |  |
| ref2 | 80 | 19.6 | 29.1 | 10.3 | 15.6 | -1.9 [-4.9, +1.1] | -1.0 [-3.8, +1.7] | -0.1 [-1.4, +1.2] | -0.7 [-2.3, +0.8] | 13.4 | 0.15 | 28.15 | 0.07 | 0.0 | 0.0 | 0.0 | DROP | lenient interval not above 0 |
| base | 80 | 22.3 | 31.3 | 16.0 | 22.2 | +0.3 [-2.5, +3.0] | +1.7 [-0.9, +4.2] | +5.6 [+3.9, +7.3] | +5.9 [+3.8, +7.9] | 8.43 | -4.82 | 23.4 | 0.06 | 0.0 | 0.0 | 0.0 | DROP | lenient interval not above 0 |

Diffs are paired over the same videos, 95% bootstrap interval. KEEP = lenient interval above 0, strict recall and precision not significantly lower, at most +2 calls per video, or >= 1 lenient point per extra call.
