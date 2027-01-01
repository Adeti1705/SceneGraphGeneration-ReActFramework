| run | videos | strict_R@0.5 | lenient_R@0.5 | lenient_diff | strict_diff | precision_diff | decision | frames | model_calls | focus | gate_refusals | guard_removed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 80 | 20.6 | 31.0 |  |  |  | reference | 27.68 | 13.25 | 0.05 | 0.0 | 0.0 |
| base | 80 | 23.4 | 34.7 | +3.7 [+1.0, +6.5] | +2.8 [+0.2, +5.4] | -0.1 | DROP | 73.58 | 22.76 | 2.83 | 0.54 | 2.19 |

Diffs are paired over the same videos, 95% bootstrap interval. KEEP = lenient interval above 0, strict recall and precision not lower.
