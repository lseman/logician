"""Bounded UTF-8 log previews."""


def whole_suffix(data, limit):
    """Drop continuation bytes when the left cut falls inside a character."""
    if len(data) <= limit:
        return data
    start = len(data) - limit
    for byte in data[start:start + 3]:
        if not 0x80 <= byte <= 0xBF:
            break
        start += 1
    return data[start:]


def read_tail(path, limit):
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        # Include the preceding byte so whole_suffix can detect truncation.
        stream.seek(max(0, size - limit - 1))
        data = stream.read(limit + 1)
    return size, whole_suffix(data, limit).decode(errors="replace")
