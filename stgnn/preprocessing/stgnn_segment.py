import numpy as np


def _line_sse(seq, x0, x1, y0, y1):
    """Squared error of the straight line (x0, y0) -> (x1, y1) on seq[x0:x1+1]."""
    n = int(x1) - int(x0) + 1
    if n <= 2:
        return 0.0
    pred = y0 + (y1 - y0) * np.linspace(0.0, 1.0, n)
    diff = seq[int(x0):int(x1) + 1] - pred
    return float(np.dot(diff, diff))


def stgnn_bottomup_segment(sequence, create_segment, max_error):
    """
    Bottom-up segmentation: merge adjacent segments until all have error <= max_error.
    Ensures all segments have x1 > x0 and positive durations.

    Same merge order as the original Python loop (first minimum cost on ties).
    """
    seq = np.asarray(sequence, dtype=np.float64).reshape(-1)
    n = int(seq.size)
    if n < 2:
        return []
    segments = [
        create_segment(seq, (x0, x1))
        for x0, x1 in zip(range(n - 1), range(1, n))
        if x1 > x0
    ]
    if float(max_error) == 0.0 or len(segments) < 2:
        return [seg for seg in segments if seg[2] > seg[0]]

    n_seg = len(segments)
    costs = np.empty(n_seg - 1, dtype=np.float64)
    for i in range(n_seg - 1):
        left, right = segments[i], segments[i + 1]
        if right[2] > left[0]:
            costs[i] = _line_sse(seq, left[0], right[2], left[1], right[3])
        else:
            costs[i] = np.inf

    while costs.size:
        idx = int(np.argmin(costs))
        if not (costs[idx] < max_error):
            break
        left = segments[idx]
        right = segments[idx + 1]
        segments[idx] = create_segment(seq, (left[0], right[2]))
        del segments[idx + 1]
        costs = np.delete(costs, idx)
        if idx > 0:
            prev_s, cur = segments[idx - 1], segments[idx]
            if cur[2] > prev_s[0]:
                costs[idx - 1] = _line_sse(seq, prev_s[0], cur[2], prev_s[1], cur[3])
            else:
                costs[idx - 1] = np.inf
        if idx < costs.size:
            cur, nxt = segments[idx], segments[idx + 1]
            if nxt[2] > cur[0]:
                costs[idx] = _line_sse(seq, cur[0], nxt[2], cur[1], nxt[3])
            else:
                costs[idx] = np.inf
    return [seg for seg in segments if seg[2] > seg[0]]

def stgnn_topdown_segment(sequence, create_segment, max_error, seq_range=None):
    """
    Top-down segmentation: recursively split sequence at the point that minimizes error until all segments have error <= max_error.
    Ensures all segments have x1 > x0 and positive durations.
    """
    if seq_range is None:
        seq_range = (0, len(sequence)-1)
    if seq_range[1] <= seq_range[0]:
        return []
    bestlefterror, bestleftsegment = float('inf'), None
    bestrighterror, bestrightsegment = float('inf'), None
    bestidx = None
    for idx in range(seq_range[0]+1, seq_range[1]):
        if idx > seq_range[0]:
            segment_left = create_segment(sequence, (seq_range[0], idx))
            segment_right = create_segment(sequence, (idx, seq_range[1]))
            error_left = np.sum((sequence[seq_range[0]:idx+1] - np.linspace(segment_left[1], segment_left[3], idx-seq_range[0]+1))**2)
            error_right = np.sum((sequence[idx:seq_range[1]+1] - np.linspace(segment_right[1], segment_right[3], seq_range[1]-idx+1))**2)
            if error_left + error_right < bestlefterror + bestrighterror:
                bestlefterror, bestrighterror = error_left, error_right
                bestleftsegment, bestrightsegment = segment_left, segment_right
                bestidx = idx
    if bestidx is None:
        return []
    leftsegs = stgnn_topdown_segment(sequence, create_segment, max_error, (seq_range[0], bestidx)) if bestlefterror > max_error else [bestleftsegment]
    rightsegs = stgnn_topdown_segment(sequence, create_segment, max_error, (bestidx, seq_range[1])) if bestrighterror > max_error else [bestrightsegment]
    # Filter out any segments with x1 <= x0
    return [seg for seg in (leftsegs + rightsegs) if seg[2] > seg[0]]

def stgnn_slidingwindow_segment(sequence, create_segment, max_error, seq_range=None):
    """
    Sliding window segmentation: expand window until error > max_error, then start new segment.
    Ensures all segments have x1 > x0 and positive durations.
    """
    if seq_range is None:
        seq_range = (0, len(sequence)-1)
    start = seq_range[0]
    end = start
    result_segment = create_segment(sequence, (seq_range[0], seq_range[1]))
    segments = []
    while end < seq_range[1]:
        end += 1
        if end > start:
            test_segment = create_segment(sequence, (start, end))
            error = np.sum((sequence[start:end+1] - np.linspace(test_segment[1], test_segment[3], end-start+1))**2)
            if error <= max_error:
                result_segment = test_segment
            else:
                if result_segment[2] > result_segment[0]:
                    segments.append(result_segment)
                start = end-1
                result_segment = create_segment(sequence, (start, seq_range[1]))
    if result_segment[2] > result_segment[0]:
        segments.append(result_segment)
    return segments

def stgnn_create_segment(sequence, idx_pair):
    x0, x1 = idx_pair
    y0, y1 = sequence[x0], sequence[x1]
    return (x0, y0, x1, y1)
