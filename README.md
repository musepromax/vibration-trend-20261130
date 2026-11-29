# Vibration Trend Classification and Onset Estimation

Entry for make.fun's "Vibration Trend Classification and Onset Estimation"
bounty ($20, winner takes all). `main.py` (Python 3.13, standard library
only, no network, deterministic) reads one JSON line per case
`{"timestamps": [...days...], "values": [...]}` from `MAKEFUN_INPUT_DIR`
and writes `{"label": ..., "onset_time": ...}` per case to
`MAKEFUN_OUTPUT_DIR`.

Method: work in log space; separate inactive floor readings (a tight low
cluster far below the active level) from active readings, glitches counted
for the active span but not for the level; apply the insufficient-data
rules (fewer than 15 active readings, or an active span under 14 days,
or a tail-only departure of 2-5 readings under 7 days); smooth the
active level into ~3-day bins and fit spike / rising / step shapes
against a constant level; onset by threshold-crossing on the smoothed
series, taken as the midpoint between the adjacent active readings
bracketing the crossing.
