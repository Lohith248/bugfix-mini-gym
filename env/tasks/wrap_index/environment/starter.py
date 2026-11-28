def wrap_index(i, n):
    if n <= 0:
        raise ValueError("n must be positive")
    if i < 0:
        return i
    return i % n
