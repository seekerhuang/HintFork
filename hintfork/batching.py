def partitions(lengths, *, max_rows=32, max_positions=16384):
    assert max_rows > 0 and max_positions > 0
    result = []
    current = []
    width = 0
    for index, length in enumerate(lengths):
        length = int(length)
        if length <= 0 or length > max_positions:
            raise ValueError(
                f"Input length {length} exceeds the physical prefill budget; no input was truncated."
            )
        if current and (
            len(current) + 1 > max_rows or max(width, length) * (len(current) + 1) > max_positions
        ):
            result.append(current)
            current = []
            width = 0
        current.append(index)
        width = max(width, length)
    if current:
        result.append(current)
    return result
