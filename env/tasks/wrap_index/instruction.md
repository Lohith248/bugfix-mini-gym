Fix `wrap_index` in starter.py.

`wrap_index(i, n)` returns an index in `0 .. n-1` for any integer `i` when `n > 0`.
`wrap_index(-1, 5)` is `4`. `wrap_index(5, 5)` is `0`.
If `n <= 0`, raise `ValueError`.

This task is held out of training. Replace starter.py with the full fixed file. Tests stay hidden.
