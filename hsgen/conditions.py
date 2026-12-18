"""Condition encodings for the four-second HSGen A-4000 model.

See docs/conditioning.md for the source and interpretation of the aggregate
tables. Inference uses no example waveform, recording ID or individual timing.
"""

from numbers import Integral, Real

import numpy as np


HR_MIN, HR_MAX = 60, 150
DURATION_MIN, DURATION_MAX = 4, 16
STRIDE_SECONDS = 2
SAMPLE_RATE = 4_000
WINDOW_SAMPLES = 4 * SAMPLE_RATE
FRAME_HOP = 40  # 10 ms in the original 4 kHz domain.

# Order and values are fixed by the five categorical embeddings in A-4000.
TOKEN_MAPS = {
    "site": {"missing": 0, "AV": 1, "PV": 2, "TV": 3, "MV": 4},
    "presence": {"missing": 0, "Absent": 1, "Present": 2},
    "timing": {
        "missing": 0,
        "Early-systolic": 1,
        "Holosystolic": 2,
        "Mid-systolic": 3,
        "Late-systolic": 4,
    },
    "grade": {"missing": 0, "I/VI": 1, "II/VI": 2, "III/VI": 3},
    "shape": {
        "missing": 0,
        "Plateau": 1,
        "Decrescendo": 2,
        "Diamond": 3,
        "Crescendo": 4,
    },
}

# Each row contains bpm, S1 length, S1-to-S2 onset interval and S2 length.
# The durations are patient-weighted medians in milliseconds.
_TIMING_MS = np.array([
    [60, 136.0, 320.0, 120.0],
    [70, 123.875, 300.0, 120.0],
    [80, 123.25, 280.0, 120.0],
    [90, 120.0, 280.0, 115.875],
    [100, 120.0, 260.0, 100.0],
    [110, 120.0, 257.0, 100.0],
    [120, 120.0, 240.0, 100.0],
    [130, 110.0, 221.25, 100.0],
    [140, 100.0, 218.5, 80.0],
    [150, 87.5, 201.0, 79.875],
])

# Unique patients among eligible windows, independently counted for every
# filter. A zero index in a fine-label axis means no filter on that field.
# Axes: site - 1, timing, grade, shape. Never sum cells across visits.
_ABSENT_COUNTS = (449, 513, 489, 470)
_PRESENT_COUNTS = (
    (  # AV
        ((75, 0, 2, 5, 1), (3, 0, 1, 1, 1), (1, 0, 1, 0, 0), (4, 0, 0, 4, 0)),
        ((1, 0, 1, 0, 0), (0, 0, 0, 0, 0), (1, 0, 1, 0, 0), (0, 0, 0, 0, 0)),
        ((3, 0, 1, 1, 1), (2, 0, 1, 0, 1), (0, 0, 0, 0, 0), (1, 0, 0, 1, 0)),
        ((4, 0, 0, 4, 0), (1, 0, 0, 1, 0), (0, 0, 0, 0, 0), (3, 0, 0, 3, 0)),
        ((0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0)),
    ),
    (  # PV
        ((91, 29, 11, 7, 1), (24, 15, 6, 3, 0), (11, 8, 3, 1, 0), (12, 6, 2, 3, 1)),
        ((21, 12, 10, 0, 0), (10, 5, 5, 0, 0), (9, 7, 3, 0, 0), (2, 0, 2, 0, 0)),
        ((21, 16, 2, 2, 1), (12, 9, 1, 2, 0), (1, 1, 0, 0, 0), (8, 6, 1, 0, 1)),
        ((5, 1, 0, 4, 0), (1, 1, 0, 0, 0), (1, 0, 0, 1, 0), (3, 0, 0, 3, 0)),
        ((1, 0, 0, 1, 0), (1, 0, 0, 1, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0)),
    ),
    (  # TV
        ((98, 33, 9, 6, 0), (24, 16, 8, 0, 0), (12, 11, 1, 0, 0), (13, 7, 0, 6, 0)),
        ((18, 11, 7, 0, 0), (14, 7, 7, 0, 0), (4, 4, 0, 0, 0), (0, 0, 0, 0, 0)),
        ((29, 22, 2, 5, 0), (10, 9, 1, 0, 0), (8, 7, 1, 0, 0), (12, 7, 0, 5, 0)),
        ((1, 0, 0, 1, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (1, 0, 0, 1, 0)),
        ((0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0)),
    ),
    (  # MV
        ((95, 18, 7, 1, 0), (19, 14, 5, 0, 0), (3, 2, 1, 0, 0), (4, 2, 1, 1, 0)),
        ((8, 3, 5, 0, 0), (7, 3, 4, 0, 0), (1, 0, 1, 0, 0), (0, 0, 0, 0, 0)),
        ((16, 15, 2, 0, 0), (12, 11, 1, 0, 0), (2, 2, 0, 0, 0), (3, 2, 1, 0, 0)),
        ((1, 0, 0, 1, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (1, 0, 0, 1, 0)),
        ((0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0)),
    ),
)


def _attributes(site, presence, timing, grade, shape):
    """Validate labels, representing unspecified fine attributes by token 0."""
    attrs = []
    values = (site, presence, timing, grade, shape)
    for field, value in zip(TOKEN_MAPS, values):
        if field in ("timing", "grade", "shape") and value is None:
            attrs.append(0)
        elif not isinstance(value, str) or not TOKEN_MAPS[field].get(value):
            raise ValueError(f"Invalid {field}")
        else:
            attrs.append(TOKEN_MAPS[field][value])
    if presence == "Absent" and any(attrs[2:]):
        raise ValueError("An absent murmur cannot have a timing, grade or shape")
    return attrs


def support_count(site, presence, timing=None, grade=None, shape=None) -> int:
    """Count eligible patients with the specified labels at a site, across HRs.

    A field set to None imposes no filter. Zero support denotes a novel
    combination of known labels and does not prevent exploratory generation.
    """
    s, p, t, g, h = _attributes(site, presence, timing, grade, shape)
    if p == TOKEN_MAPS["presence"]["Absent"]:
        return _ABSENT_COUNTS[s - 1]
    return _PRESENT_COUNTS[s - 1][t][g][h]


def _duration(seconds) -> int:
    if isinstance(seconds, bool) or not isinstance(seconds, Integral) or not (
        DURATION_MIN <= seconds <= DURATION_MAX
    ):
        raise ValueError(f"Duration must be a whole number from {DURATION_MIN} to {DURATION_MAX} seconds")
    return int(seconds)


def window_starts(duration: int) -> tuple[int, ...]:
    """Return starts in seconds for the complete 4 s windows covering a request.

    With a 2 s stride the last window extends one second beyond an odd request.
    The engine generates through that window and crops the final waveform.
    """
    stop = _duration(duration) - WINDOW_SAMPLES // SAMPLE_RATE + STRIDE_SECONDS
    return tuple(range(0, stop, STRIDE_SECONDS))


def _phase_edges(hr: float, duration: int = 4) -> np.ndarray:
    """Regular schedule, including full phases crossing each crop boundary."""
    bpm, *columns = _TIMING_MS.T
    s1, s2_onset, s2 = (np.interp(hr, bpm, col) / 1000 for col in columns)
    period = 60.0 / hr
    first_s1 = (period - s2_onset - s2) / 2  # Start in mid-diastole.
    onsets = first_s1 + np.arange(-1, int(duration / period) + 2) * period
    edges = onsets[:, None] + np.array([0.0, s1, s2_onset, s2_onset + s2])
    # Round absolute times once. Rounding each period would accumulate drift.
    return np.rint(edges.ravel() * SAMPLE_RATE).astype(np.int64)


def encode(hr, site, presence, timing=None, grade=None, shape=None, *, duration=4):
    """Return (attribute IDs, phase IDs, phase progress) on one continuous clock.

    The attribute vector has five IDs. Both timing vectors have duration * 100
    + 1 frames. Phase IDs 0 through 3 indicate S1, systole, S2 and diastole.
    HR is passed separately to the network.
    """
    if isinstance(hr, bool) or not isinstance(hr, Real) or not HR_MIN <= hr <= HR_MAX:
        raise ValueError(f"Heart rate must be a number from {HR_MIN} to {HR_MAX} bpm")
    duration = _duration(duration)
    attrs = np.asarray(_attributes(site, presence, timing, grade, shape), dtype=np.int64)
    edges = _phase_edges(float(hr), duration)
    frames = np.arange(0, duration * SAMPLE_RATE + 1, FRAME_HOP)
    # At each 4 s window's right endpoint, keep the phase of its last audio
    # sample, as in training. All overlapping windows share this decision.
    lookup = frames.copy()
    step = STRIDE_SECONDS * SAMPLE_RATE // FRAME_HOP
    lookup[WINDOW_SAMPLES // FRAME_HOP::step] -= 1
    idx = np.searchsorted(edges, lookup, side="right") - 1
    phase = (idx % 4).astype(np.uint8)
    # Use the full duration even when the first or last phase is truncated.
    progress = (frames - edges[idx]) / (edges[idx + 1] - edges[idx])
    return attrs, phase, progress.astype(np.float32)
