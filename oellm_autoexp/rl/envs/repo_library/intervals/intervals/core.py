"""Operations on closed intervals given as (start, end) tuples with start <= end."""


def validate(interval):
    start, end = interval
    if start > end:
        raise ValueError(f"invalid interval {interval}")
    return start, end


def overlaps(a, b):
    """True if the closed intervals a and b share at least one point."""
    a0, a1 = validate(a)
    b0, b1 = validate(b)
    return a0 <= b1 and b0 <= a1


def merge(intervals):
    """Merge overlapping or touching intervals; returns a sorted list of tuples."""
    if not intervals:
        return []
    ordered = sorted(validate(i) for i in intervals)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end + 1:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def total_length(intervals):
    """Number of integer points covered by the union of the intervals."""
    return sum(end - start + 1 for start, end in merge(intervals))


def contains(intervals, point):
    """True if any interval contains the point."""
    for start, end in intervals:
        if start <= point <= end:
            return True
    return False


def insert(intervals, new):
    """Insert an interval into a merged list and keep it merged."""
    return merge(list(intervals) + [validate(new)])
