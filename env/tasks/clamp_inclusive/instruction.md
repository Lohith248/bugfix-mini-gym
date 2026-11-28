Fix `clamp` in starter.py.

`clamp(x, lo, hi)` returns `x` limited to the inclusive range from `lo` through `hi`.
`clamp(5, 0, 5)` is `5`. `clamp(-1, 0, 5)` is `0`. `clamp(9, 0, 5)` is `5`.
If `lo > hi`, raise `ValueError`.

Replace starter.py with the full fixed file. Tests stay hidden.
