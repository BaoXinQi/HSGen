# How the controls become HSGen inputs

Selecting 80 bpm sets a target of one beat every 750 ms. The demo builds a
regular timing schedule, gives it to the model alongside the selected labels,
and asks the model to generate the sound. The predicted audio can deviate
from the request. The schedule contains no recorded heart sounds, individual
patient annotations or instructions about how loud a murmur should be.

## What the choices mean

The A-4000 model accepts five categorical tokens and a separate heart rate.
The order below matches its embedding layers. Valid tokens start at 1 in
each row. Token 0 represents a missing input.

| Field | Values in token order |
|---|---|
| Auscultation site | AV (aortic), PV (pulmonary), TV (tricuspid), MV (mitral) |
| Murmur presence | Absent, Present |
| Systolic timing | Early-systolic, Holosystolic, Mid-systolic, Late-systolic |
| Grade | I/VI, II/VI, III/VI |
| Shape | Plateau, Decrescendo, Diamond, Crescendo |

Site and presence are required. Leave any fine attribute unspecified by
passing `None` in Python or `null` in JSON. An absent murmur requires all
three to be unspecified. An unspecified attribute receives token 0. No
label is randomly filled in. The model has no disease input.

## What the patient count means

The support count measures how many distinct patients had at least one
eligible recording at the selected site with all the specified labels.
It includes all heart rates. A patient can have multiple visits and counts
once in a given query. Counts across choices can overlap.

| Selected filters | Eligible patients |
|---|---:|
| MV, Present | 95 |
| MV, Present, Holosystolic, III/VI | 3 |
| Same, with Plateau | 2 |
| Same, with Decrescendo | 1 |
| Same, with Diamond | 0 |

An unseen combination can still be requested for exploration. Small counts
indicate limited examples. These counts describe the **candidate training
pool**. They do not measure exposure after random sampling, model accuracy,
or whether clinicians would recognize the requested features. When a fine
attribute is omitted, the count includes all values of that attribute.
The model's missing-value token can be much less common than this count
suggests.

### Source of the aggregate counts

A-4000 used a screened pool from CirCor DigiScope v1.0.3. The four sites
were eligible for recordings from visits labeled absent, or for sites
explicitly marked as having an audible murmur. Only the most audible site
received the available systolic timing, grade and shape labels.

The scan considered overlapping four-second windows with at least three
complete S1–S1 intervals and excluded windows overlapping reserved audio
regions. It required positive 20–200 Hz power contrast between S1/S2
and the intervening intervals. It rejected windows with a low spectral
quality ratio in any of three overlapping three-second excerpts (below
0.30), more than half of total power above 500 Hz, at least four consecutive
samples at the same clipping rail, a flat run of 200 or more samples, or
more than half of the energy concentrated in a 50 ms interval.

The resulting pool included **24,871 windows from 2,409 recordings and 741
patients**. For each of the 404 legal sets of filters we counted distinct
patients after applying the selected labels. This handles repeated visits
without retaining any patient identifiers in the demo.

## How the beat times are chosen

The demo accepts **60–150 bpm**, which spans 24,704 of the 24,871 eligible
windows (99.33%). This is a practical input range for this dataset. It
provides no guarantee of equal performance across rates.

The measured rate of each window is 60 divided by its median complete S1
interval in seconds. For each reference rate we selected eligible windows
within ±5 bpm, pooled across sites and labels. Within a recording we counted
each complete S1-to-S2 sequence once by its absolute S1 onset, even if it
appeared in several overlapping windows. We computed the median of each
duration within each patient and then the median across patients. Adjacent
rate bands can overlap.

| Reference bpm | Patients | Unique sequences | S1 duration (ms) | S1 to S2 onset (ms) | S2 duration (ms) |
|---:|---:|---:|---:|---:|---:|
| 60 | 32 | 532 | 136 | 320 | 120 |
| 70 | 116 | 3,317 | 123.875 | 300 | 120 |
| 80 | 222 | 7,047 | 123.25 | 280 | 120 |
| 90 | 321 | 11,274 | 120 | 280 | 115.875 |
| 100 | 365 | 14,767 | 120 | 260 | 100 |
| 110 | 348 | 13,030 | 120 | 257 | 100 |
| 120 | 267 | 11,759 | 120 | 240 | 100 |
| 130 | 165 | 4,910 | 110 | 221.25 | 100 |
| 140 | 63 | 2,000 | 100 | 218.5 | 80 |
| 150 | 21 | 490 | 87.5 | 201 | 79.875 |

For intermediate rates we linearly interpolate each duration. Each beat
starts with S1, then the systolic interval, S2 and the remaining diastolic
interval. The first frame falls in mid-diastole. We round each absolute
boundary to the 4 kHz sample grid, preserving the requested mean period.
Changing labels or seed while keeping the rate fixed leaves this schedule
unchanged. This mode does not model beat-to-beat variability.

## How longer requests keep one beat schedule

The demo accepts **4–16 seconds** in whole seconds. A-4000 always receives
four-second windows. The encoder computes beat boundaries once across the
entire synthesis interval, then the engine takes windows starting at
0, 2, 4 seconds and so on. Only the first window starts in mid-diastole by
design. Every later window begins at the phase determined by the same
clock. For example, at 80 bpm a two-second step spans two and two-thirds
beats, so resetting the phase after each step would shift the beat times.

Each four-second window has 401 frames at 10 ms intervals, including both
endpoints. Adjacent windows share 201 identical frames of timing input.
Each frame carries four phase indicators and a fractional progress value
within the full phase, even when the phase extends outside the window.
At each window's right endpoint we assign the phase of its last audio
sample, matching the original training transform.

| Request | Window starts (s) | Generated span | Delivered span |
|---|---|---|---|
| 4 s | 0 | 4 s | 4 s |
| 8 s | 0, 2, 4 | 8 s | 8 s |
| 15 s | 0, 2, 4, 6, 8, 10, 12 | 16 s | First 15 s |
| 16 s | 0, 2, 4, 6, 8, 10, 12 | 16 s | 16 s |

For an odd duration the engine completes the last window and trims one
second from the end. This keeps the model input shape fixed. The shared
clock ensures that the timing instructions agree in the overlap. Generated
audio may still vary across joins or miss a target beat.

[Condition encoder](../hsgen/conditions.py) · [Unit tests](../tests/test_conditions.py)
