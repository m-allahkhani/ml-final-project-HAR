"""WISDM v1.1 parsing, leakage-safe segmentation and window construction.

The parser is an independent re-implementation of the logic used by the
original ``har_poc`` package in the repository root. It is vectorised (the
raw file has ~1.09 million records) but keeps the same definitions:

* a window never crosses a participant boundary;
* a window never crosses an activity change;
* a window never crosses a long recording gap;
* windows inside one contiguous activity segment are produced with a fixed
  stride, and no window is padded.

Compared with the baseline, two extra pieces of information are stored for
every window and are needed by the sequence models (PT6/PT7):

* ``recording_segment`` -- the contiguous recording (participant + gap-only
  segmentation, *ignoring activity labels*) a window belongs to.  Sequence
  models group windows with this identifier, so activity transitions inside a
  recording remain visible and are not handed to the model as known
  boundaries.
* ``start_time`` / ``end_time`` -- timestamps in seconds since the first
  record of the participant, used only to order windows in time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASS_INDEX, DATA_PATH, STEP_SIZE, WINDOW_SIZE

ACTIVITY_MAP = {
    "walking": "Walking",
    "jogging": "Jogging",
    "upstairs": "Upstairs",
    "downstairs": "Downstairs",
    "sitting": "Sitting",
    "standing": "Standing",
}

COLUMNS = ["user_id", "activity", "timestamp", "x", "y", "z"]

# A recording (sequence) is broken only by a pause longer than this, never by
# an activity change. 1 s = 20 nominal samples; shorter stalls are sampling
# dropouts, not session boundaries.
RECORDING_GAP_SECONDS = 1.0


# --------------------------------------------------------------------------
# Raw parsing
# --------------------------------------------------------------------------
def detect_timestamp_unit(timestamps: np.ndarray) -> tuple[str, float]:
    """Return (unit_name, scale_to_seconds) for raw WISDM timestamps.

    The unit is inferred from the *sampling interval* rather than from the
    absolute timestamp value: WISDM timestamps are nanoseconds since device
    boot, so their magnitude differs between participants, while the median
    interval is ~5e7 ns = 0.05 s for every participant. The candidate factor
    that places the median interval closest to the nominal sampling period
    (1/20 s) is selected.
    """
    values = np.asarray(timestamps, dtype=float)
    diffs = np.diff(np.sort(values))
    diffs = diffs[diffs > 0]
    reference = float(np.median(diffs)) if diffs.size else float(np.median(np.abs(values)))

    candidates = [("nanoseconds", 1e-9), ("microseconds", 1e-6),
                  ("milliseconds", 1e-3), ("seconds", 1.0)]
    target = 1.0 / 20.0  # nominal 20 Hz sampling period in seconds
    best = min(candidates, key=lambda item: abs(np.log10(max(reference * item[1], 1e-12) / target)))
    return best

def load_raw_wisdm(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw ``WISDM_ar_v1.1_raw.txt`` file without dropping anything.

    Every whitespace-separated token becomes one row, in the original file
    order.  Malformed records are kept and flagged with the ``n_fields``,
    ``has_numeric_fields``, ``is_known_activity`` and ``is_valid`` columns so
    they can be inspected by the caller.
    """
    path = Path(path) if path is not None else DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download WISDM_ar_v1.1_raw.txt from the official "
            "WISDM page and place it under data/raw/."
        )

    text = path.read_text(encoding="utf-8", errors="replace")
    tokens = pd.Series(text.split(), dtype="object")
    tokens = tokens.str.rstrip(";")           # z-field has a trailing ';'
    n_fields = (tokens.str.count(",") + 1).to_numpy()

    parts = tokens.str.split(",", expand=True, n=len(COLUMNS) - 1)
    for i in range(parts.shape[1], len(COLUMNS)):
        parts[i] = pd.NA
    parts = parts.iloc[:, :len(COLUMNS)]
    parts.columns = COLUMNS

    frame = pd.DataFrame({
        "user_id":      parts["user_id"].astype("string").str.strip(),
        "activity_key": parts["activity"].astype("string").str.strip().str.lower(),
        "timestamp":    pd.to_numeric(parts["timestamp"], errors="coerce"),
        "x":            pd.to_numeric(parts["x"], errors="coerce"),
        "y":            pd.to_numeric(parts["y"], errors="coerce"),
        "z":            pd.to_numeric(parts["z"], errors="coerce"),
    })

    # Human-readable activity label (NA where activity_key is not in ACTIVITY_MAP)
    frame["activity"] = frame["activity_key"].map(ACTIVITY_MAP)

    # *** This is the line that used to KeyError.  Map from activity_key,
    #     which is guaranteed to exist, and use the nullable Int8 dtype so
    #     unresolved codes stay as pd.NA instead of crashing. ***
    frame["activity_code"] = frame["activity"].map(CLASS_INDEX).astype("Int8")

    # ---- per-row diagnostics (nothing is dropped) ----
    frame["n_fields"] = n_fields
    frame["has_numeric_fields"] = (
        frame[["timestamp", "x", "y", "z"]].notna().all(axis=1)
    )
    frame["is_known_activity"] = frame["activity"].notna()
    frame["is_valid"] = (
        (frame["n_fields"] == len(COLUMNS))
        & frame["has_numeric_fields"]
        & frame["is_known_activity"]
    )

    frame["user_id"] = frame["user_id"].astype(str)
    frame.attrs["n_raw_tokens"] = int(len(tokens))
    return frame


def load_wisdm(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw ``WISDM_ar_v1.1_raw.txt`` file.

    Malformed lines (missing fields, non-numeric values, header text) are
    dropped and counted so that the audit can report them.
    """
    path = Path(path) if path is not None else DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download WISDM_ar_v1.1_raw.txt from the official "
            "WISDM page and place it under data/raw/."
        )

    text = path.read_text(encoding="utf-8", errors="replace")
    tokens = pd.Series(text.split(), dtype="object")
    # every record terminates with ';' (historically appended to the z field)
    tokens = tokens.str.rstrip(";")
    tokens = tokens[tokens.str.count(",") == 5]
    parts = tokens.str.split(",", expand=True)
    parts.columns = COLUMNS

    frame = pd.DataFrame({
        "user_id": parts["user_id"].astype(str).str.strip(),
        "activity_key": parts["activity"].astype(str).str.strip().str.lower(),
        "timestamp": pd.to_numeric(parts["timestamp"], errors="coerce"),
        "x": pd.to_numeric(parts["x"], errors="coerce"),
        "y": pd.to_numeric(parts["y"], errors="coerce"),
        "z": pd.to_numeric(parts["z"], errors="coerce"),
    })
    n_raw_fields = len(tokens)
    frame = frame.dropna(subset=["timestamp", "x", "y", "z"])
    frame["activity"] = frame["activity_key"].map(ACTIVITY_MAP)
    n_non_target = int(frame["activity"].isna().sum())
    frame = frame.dropna(subset=["activity"])
    frame = frame.drop(columns=["activity_key"])
    frame.attrs["n_lines_with_six_fields"] = int(n_raw_fields)
    frame.attrs["n_dropped_non_numeric"] = int(n_raw_fields - len(frame) - n_non_target)
    frame.attrs["n_dropped_other_activity"] = n_non_target

    frame["user_id"] = frame["user_id"].astype(str)
    frame = frame.sort_values(["user_id", "timestamp"], kind="stable").reset_index(drop=True)
    frame["activity_code"] = frame["activity"].map(CLASS_INDEX).astype("int8")

    if frame["user_id"].nunique() < 2:
        raise ValueError("At least two participants are required for a subject-wise split.")
    return frame


def parse_summary(frame: pd.DataFrame) -> dict:
    """Descriptive statistics of the parsed raw table (used by the audit)."""
    counts = frame["activity"].value_counts().reindex(
        [name for name in CLASS_INDEX]
    ).fillna(0).astype(int)
    return {
        "records": int(len(frame)),
        "participants": int(frame["user_id"].nunique()),
        "participant_ids": sorted(frame["user_id"].unique().tolist(), key=lambda v: int(v)),
        "records_per_activity": {k: int(v) for k, v in counts.items()},
        "dropped_non_numeric": frame.attrs.get("n_dropped_non_numeric", None),
        "dropped_other_activity": frame.attrs.get("n_dropped_other_activity", None),
        "duplicate_timestamps": int(frame.duplicated(["user_id", "timestamp"]).sum()),
    }


# --------------------------------------------------------------------------
# Windowing
# --------------------------------------------------------------------------
@dataclass
class WindowSet:
    """Container for pure-activity sliding windows."""

    X: np.ndarray                 # (n, window_size, 3) float32
    labels: np.ndarray            # (n,) int8 class indices
    subjects: np.ndarray          # (n,) str participant ids
    activity_segment: np.ndarray  # (n,) int32 unique per (participant, activity run)
    recording_segment: np.ndarray  # (n,) int32 unique per (participant, gap run)
    start_time: np.ndarray        # (n,) float64 seconds since participant start
    end_time: np.ndarray          # (n,) float64
    window_size: int = WINDOW_SIZE
    step_size: int = STEP_SIZE
    metadata: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(len(self.labels))

    def subset(self, mask: np.ndarray) -> "WindowSet":
        return WindowSet(
            X=self.X[mask], labels=self.labels[mask], subjects=self.subjects[mask],
            activity_segment=self.activity_segment[mask],
            recording_segment=self.recording_segment[mask],
            start_time=self.start_time[mask], end_time=self.end_time[mask],
            window_size=self.window_size, step_size=self.step_size,
            metadata=self.metadata,
        )


def _segmentation_bounds(times: np.ndarray, labels: np.ndarray,
                         gap_factor: float, gap_floor: float,
                         use_activity: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return start/stop indices of contiguous segments.

    A new segment starts when the label changes (only if ``use_activity``) or
    when the time difference to the previous sample exceeds
    ``max(gap_factor * median_step, gap_floor)``.
    """
    diffs = np.diff(times)
    positive = diffs[diffs > 0]
    median_step = float(np.median(positive)) if positive.size else 0.0
    threshold = max(gap_factor * median_step, gap_floor)

    gap_breaks = np.r_[False, diffs > threshold]
    if use_activity:
        label_breaks = np.r_[False, labels[1:] != labels[:-1]]
        breaks = gap_breaks | label_breaks
    else:
        breaks = gap_breaks
    boundaries = np.flatnonzero(breaks)
    starts = np.r_[0, boundaries]
    stops = np.r_[boundaries, len(times)]
    return starts, stops


def make_windows(frame: pd.DataFrame, window_size: int = WINDOW_SIZE,
                 step_size: int = STEP_SIZE) -> WindowSet:
    """Create pure-activity windows and the metadata needed by later stages."""
    if window_size < 2 or step_size < 1:
        raise ValueError("window_size must be >= 2 and step_size must be >= 1.")

    scale_seconds = detect_timestamp_unit(frame["timestamp"].to_numpy(dtype=float))[1]

    windows, labels, subjects = [], [], []
    activity_segments, recording_segments = [], []
    start_times, end_times = [], []
    next_activity_segment = 0
    next_recording_segment = 0

    for user_id, user_frame in frame.groupby("user_id", sort=True):
        user_frame = user_frame.sort_values("timestamp", kind="stable")
        times = user_frame["timestamp"].to_numpy(dtype=float) * scale_seconds
        times = times - times[0]
        labels_user = user_frame["activity_code"].to_numpy(dtype=np.int8)
        signal = user_frame[["x", "y", "z"]].to_numpy(dtype=np.float32)

        # Activity segments govern windowing; recording segments (gap only)
        # govern temporal sequences. Both use the same gap criterion.
        act_starts, act_stops = _segmentation_bounds(
            times, labels_user, gap_factor=3.0, gap_floor=1e-6, use_activity=True)
        rec_starts, rec_stops = _segmentation_bounds(
            times, labels_user, gap_factor=3.0, gap_floor=RECORDING_GAP_SECONDS,
            use_activity=False)

        # Map every sample to its recording segment id.
        sample_recording = np.zeros(len(times), dtype=np.int32)
        for k, (start, stop) in enumerate(zip(rec_starts, rec_stops)):
            sample_recording[start:stop] = next_recording_segment + k
        next_recording_segment += len(rec_starts)

        for start, stop in zip(act_starts, act_stops):
            length = stop - start
            if length < window_size:
                continue
            activity_segment_id = next_activity_segment
            next_activity_segment += 1
            activity = int(labels_user[start])
            for offset in range(0, length - window_size + 1, step_size):
                lo = start + offset
                hi = lo + window_size
                windows.append(signal[lo:hi])
                labels.append(activity)
                subjects.append(user_id)
                activity_segments.append(activity_segment_id)
                recording_segments.append(int(sample_recording[lo]))
                start_times.append(float(times[lo]))
                end_times.append(float(times[hi - 1]))

    if not windows:
        raise ValueError("No windows were created; check the input file and settings.")

    metadata = {
        "window_size": window_size,
        "step_size": step_size,
        "timestamp_unit": detect_timestamp_unit(frame["timestamp"].to_numpy(dtype=float))[0],
        "n_activity_segments": int(next_activity_segment),
        "n_recording_segments": int(next_recording_segment),
    }
    return WindowSet(
        X=np.stack(windows).astype(np.float32),
        labels=np.asarray(labels, dtype=np.int8),
        subjects=np.asarray(subjects),
        activity_segment=np.asarray(activity_segments, dtype=np.int32),
        recording_segment=np.asarray(recording_segments, dtype=np.int32),
        start_time=np.asarray(start_times, dtype=np.float64),
        end_time=np.asarray(end_times, dtype=np.float64),
        window_size=window_size,
        step_size=step_size,
        metadata=metadata,
    )


def sequence_index_groups(windows: WindowSet, min_length: int = 2) -> list[np.ndarray]:
    """Group window indices into time-ordered contiguous recordings.

    Grouping uses only participant identity and recording continuity (gaps in
    the timestamp stream). Activity labels are *never* consulted, so the
    sequences contain genuine activity transitions and remain usable for a
    realistic sequential evaluation.
    """
    groups: list[np.ndarray] = []
    order = np.lexsort((windows.start_time, windows.recording_segment))
    for segment_id in np.unique(windows.recording_segment[order]):
        idx = order[windows.recording_segment[order] == segment_id]
        idx = idx[np.argsort(windows.start_time[idx], kind="stable")]
        if len(idx) >= min_length:
            groups.append(idx.astype(int))
    return groups


def sampling_rate_report(frame: pd.DataFrame) -> dict:
    """Measure the empirical sampling interval per participant."""
    rows = []
    for user_id, user_frame in frame.groupby("user_id", sort=True):
        times = np.sort(user_frame["timestamp"].to_numpy(dtype=float))
        diffs = np.diff(times)
        diffs = diffs[diffs > 0]
        if not diffs.size:
            continue
        scale = detect_timestamp_unit(times)[1]
        intervals = diffs * scale
        rows.append({
            "user_id": user_id,
            "median_interval_s": float(np.median(intervals)),
            "p95_interval_s": float(np.percentile(intervals, 95)),
            "max_interval_s": float(intervals.max()),
            "implied_hz": float(1.0 / np.median(intervals)),
        })
    return {"per_subject": rows}
