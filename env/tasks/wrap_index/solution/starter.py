def wrap_index(i, n):
    if n <= 0:
        raise ValueError("n must be positive")
    return i % n
