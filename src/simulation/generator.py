"""Synthetic data generator for pipeline smoke tests.

Completely made-up data, only to check that every stage works end to end.
It is NOT meant for training real models.

Two generators, both returning (sensors, labels) as PyArrow tables that match
SENSOR_SCHEMA and LABEL_SCHEMA:

- generate_fixed_dataset(): small, always identical dataset (600 sensor rows by default).
- generate_day(): one full simulated day, incl. edge cases (ongoing label,
  overlapping labels, a corrected label, a deleted label).

Sensor values are driven by the labels (e.g., stress raises heart rate and EDA)
plus random noise, so a downstream model has a real signal to find.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pyarrow as pa

from config.schemas import LABEL_SCHEMA, SENSOR_SCHEMA

MS_PER_MIN = 60_000
DEFAULT_DEVICE_ID = "sim_wrist_01"
DEFAULT_TZ_OFFSET_MIN = 120  # UTC+2

CHANNELS = ("heart_rate", "eda", "skin_temp", "acc_magnitude")
#                       bpm   µS   °C    g
BASELINE = np.array([70.0, 2.0, 33.5, 0.05])
NOISE_SD = np.array([2.0, 0.1, 0.1, 0.02])

# Deltas added to BASELINE while a label is active (same channel order as CHANNELS).
ACTIVITY_EFFECTS = {
    "sleeping":      [-15.0, -0.8, 0.5, -0.04],
    "resting":       [-5.0, -0.3, 0.0, -0.02],
    "watching_tv":   [-3.0, -0.2, 0.0, -0.02],
    "studying":      [2.0, 0.4, 0.0, 0.0],
    "cooking":       [10.0, 0.3, 0.3, 0.25],
    "walking":       [25.0, 0.5, -0.5, 0.6],
    "driving_car":   [8.0, 0.8, 0.0, 0.1],
    "job_interview": [18.0, 2.5, -0.3, 0.05],
    "on_a_date":     [12.0, 1.5, 0.0, 0.05],
    "family_visit":  [5.0, 0.4, 0.0, 0.1],
    "doctor_visit":  [10.0, 1.2, 0.0, 0.02],
    "party":         [20.0, 1.8, 0.2, 0.5],
}
# Emotion effects are scaled by intensity (0..1).
EMOTION_EFFECTS = {
    "stressed":     [12.0, 2.0, -0.2, 0.0],
    "anxious":      [8.0, 1.5, -0.2, 0.0],
    "stage_fright": [10.0, 1.8, -0.3, 0.0],
    "excited":      [10.0, 1.0, 0.0, 0.05],
    "happy":        [3.0, 0.2, 0.0, 0.02],
    "laughing":     [6.0, 0.5, 0.0, 0.1],
    "irritated":    [6.0, 1.0, 0.0, 0.0],
}
PHYSICAL_EFFECTS = {
    "tired":        [-4.0, -0.2, 0.0, -0.02],
    "hungry":       [2.0, 0.1, 0.0, 0.0],
    "post_workout": [15.0, 0.8, 0.6, 0.05],
}

# Pool for generate_day(): (activity, possible emotions, possible physical states, environment).
DAY_POOL = [
    ("cooking", ["happy"], ["hungry"], "quiet_place"),
    ("walking", ["happy", "excited"], [], None),
    ("studying", ["stressed", "irritated"], ["tired"], "quiet_place"),
    ("watching_tv", ["laughing", "happy"], ["tired"], "quiet_place"),
    ("driving_car", ["stressed", "irritated"], [], "noisy_place"),
    ("job_interview", ["stressed", "stage_fright", "anxious"], [], "quiet_place"),
    ("on_a_date", ["excited", "happy", "anxious"], [], "noisy_place"),
    ("family_visit", ["happy", "laughing"], [], None),
    ("doctor_visit", ["anxious"], [], "quiet_place"),
    ("party", ["excited", "laughing"], ["tired"], "noisy_place"),
]

FIXED_START_MS = int(datetime(2026, 1, 5, 6, 0, tzinfo=timezone.utc).timestamp() * 1000)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _new_id(rng: np.random.Generator) -> str:
    """Deterministic UUID4 from the RNG, so a fixed seed gives identical ids."""
    return str(uuid.UUID(bytes=rng.bytes(16), version=4))


def _label(
    label_id: str,
    start_ms: int,
    end_ms: int | None,
    tz_offset_minutes: int,
    *,
    updated_at_ms: int,
    activity: str | None = None,
    emotions: dict[str, float] | None = None,
    physical_states: list[str] | None = None,
    environment: str | None = None,
    note: str | None = None,
    source: str = "manual",
    is_deleted: bool = False,
) -> dict:
    arousal = valence = None
    if emotions:
        # Rough made-up mapping: emotional labels imply higher arousal.
        arousal = round(min(1.0, max(emotions.values())), 2)
        negative = {"stressed", "anxious", "stage_fright", "irritated"}
        valence = round(-0.6 if negative & emotions.keys() else 0.6, 2)
    return {
        "label_id": label_id,
        "start_time_utc": start_ms,
        "end_time_utc": end_ms,
        "tz_offset_minutes": tz_offset_minutes,
        "primary_activity": activity,
        "sub_activities": None,
        "physical_states": physical_states or None,
        "environment": environment,
        "emotions": list(emotions.items()) if emotions else None,
        "arousal": arousal,
        "valence": valence,
        "note": note,
        "source": source,
        "updated_at_utc": updated_at_ms,
        "is_deleted": is_deleted,
    }


def _labels_table(rows: list[dict]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=LABEL_SCHEMA)


def resolve_labels(labels: pa.Table) -> list[dict]:
    """Current view of the label stream: newest version per label_id, deletions removed."""
    latest: dict[str, dict] = {}
    for row in labels.to_pylist():
        current = latest.get(row["label_id"])
        if current is None or row["updated_at_utc"] > current["updated_at_utc"]:
            latest[row["label_id"]] = row
    return [r for r in latest.values() if not r["is_deleted"]]


def _sensors_from_labels(
    rng: np.random.Generator,
    active_labels: list[dict],
    start_ms: int,
    n_steps: int,
    interval_ms: int,
    device_id: str,
) -> pa.Table:
    ts = start_ms + np.arange(n_steps, dtype=np.int64) * interval_ms
    signal = np.tile(BASELINE, (n_steps, 1))

    for lab in active_labels:
        end = lab["end_time_utc"] if lab["end_time_utc"] is not None else ts[-1] + 1
        mask = (ts >= lab["start_time_utc"]) & (ts < end)
        delta = np.zeros(len(CHANNELS))
        if lab["primary_activity"]:
            delta += ACTIVITY_EFFECTS.get(lab["primary_activity"], 0.0)
        for emotion, intensity in lab["emotions"] or []:
            delta += np.asarray(EMOTION_EFFECTS.get(emotion, 0.0)) * intensity
        for state in lab["physical_states"] or []:
            delta += PHYSICAL_EFFECTS.get(state, 0.0)
        signal[mask] += delta

    values = signal + rng.normal(0.0, NOISE_SD, signal.shape)
    values[:, 1] = np.maximum(values[:, 1], 0.05)  # EDA stays positive
    values[:, 3] = np.maximum(values[:, 3], 0.0)   # acceleration magnitude >= 0

    # Long format: one row per (timestamp, channel).
    return pa.Table.from_pydict(
        {
            "timestamp_utc": np.repeat(ts, len(CHANNELS)),
            "device_id": [device_id] * (n_steps * len(CHANNELS)),
            "channel": list(CHANNELS) * n_steps,
            "value": values.ravel(),
        },
        schema=SENSOR_SCHEMA,
    )


# ---------------------------------------------------------------------------
# 1. Fixed dataset
# ---------------------------------------------------------------------------
def generate_fixed_dataset(
    n_rows: int = 600,
    *,
    seed: int = 0,
    interval_s: int = 60,
    device_id: str = DEFAULT_DEVICE_ID,
    tz_offset_minutes: int = DEFAULT_TZ_OFFSET_MIN,
) -> tuple[pa.Table, pa.Table]:
    """Small, always identical dataset: n_rows sensor rows and 4 clean labels.

    With the defaults: 150 time steps x 4 channels = 600 rows (2.5 hours),
    split into 4 equal label segments.
    """
    if n_rows % len(CHANNELS) or n_rows < 4 * len(CHANNELS):
        raise ValueError(f"n_rows must be a multiple of {len(CHANNELS)} and >= {4 * len(CHANNELS)}")
    rng = np.random.default_rng(seed)
    interval_ms = interval_s * 1000
    n_steps = n_rows // len(CHANNELS)
    bounds = [FIXED_START_MS + (n_steps * i // 4) * interval_ms for i in range(5)]

    segments = [
        dict(activity="sleeping", physical_states=["tired"]),
        dict(activity="cooking", physical_states=["hungry"], environment="quiet_place"),
        dict(activity="job_interview", emotions={"stressed": 0.8, "stage_fright": 0.5},
             environment="quiet_place"),
        dict(activity="walking", emotions={"happy": 0.6}),
    ]
    rows = [
        _label(_new_id(rng), bounds[i], bounds[i + 1], tz_offset_minutes,
               updated_at_ms=bounds[i + 1] + 5 * MS_PER_MIN, **seg)
        for i, seg in enumerate(segments)
    ]
    labels = _labels_table(rows)
    sensors = _sensors_from_labels(rng, resolve_labels(labels), FIXED_START_MS,
                                   n_steps, interval_ms, device_id)
    return sensors, labels


# ---------------------------------------------------------------------------
# 2. One simulated day (for the nightly training simulation)
# ---------------------------------------------------------------------------
def day_bounds_utc(day: date, tz_offset_minutes: int = DEFAULT_TZ_OFFSET_MIN) -> tuple[int, int]:
    """[start, end) of the local calendar day, as UTC epoch ms."""
    local_midnight = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    start = int(local_midnight.timestamp() * 1000) - tz_offset_minutes * MS_PER_MIN
    return start, start + 24 * 60 * MS_PER_MIN


def generate_day(
    day: date,
    *,
    seed: int = 0,
    interval_s: int = 60,
    device_id: str = DEFAULT_DEVICE_ID,
    tz_offset_minutes: int = DEFAULT_TZ_OFFSET_MIN,
) -> tuple[pa.Table, pa.Table]:
    """One local day of made-up data. Reproducible per (seed, day).

    Timeline: sleeping 00:00-07:00, random activities until 23:00,
    then "resting" from 23:00 that is still ongoing (end_time_utc = null).

    Edge cases included every day:
    - overlapping label: an emotion-only "stressed" label on top of an activity
    - corrected label: written once with the wrong activity, then a newer version fixes it
    - deleted label: a mistaken "party" label followed by a tombstone
    """
    rng = np.random.default_rng([seed, day.toordinal()])
    day_start, day_end = day_bounds_utc(day, tz_offset_minutes)

    def at(minute: int) -> int:
        return day_start + minute * MS_PER_MIN

    rows: list[dict] = []
    # Sleep
    rows.append(_label(_new_id(rng), at(0), at(7 * 60), tz_offset_minutes,
                       updated_at_ms=at(7 * 60 + 10), activity="sleeping"))

    # Random activities 07:00-23:00
    activity_rows: list[dict] = []
    minute = 7 * 60
    while minute < 23 * 60:
        duration = int(rng.integers(30, 181))
        end_minute = min(minute + duration, 23 * 60)
        activity, emotion_opts, physical_opts, env = DAY_POOL[rng.integers(len(DAY_POOL))]
        emotions = {str(rng.choice(emotion_opts)): round(float(rng.uniform(0.3, 1.0)), 2)}
        physical = [str(rng.choice(physical_opts))] if physical_opts and rng.random() < 0.5 else None
        activity_rows.append(_label(
            _new_id(rng), at(minute), at(end_minute), tz_offset_minutes,
            updated_at_ms=at(end_minute) + 5 * MS_PER_MIN, activity=activity,
            emotions=emotions, physical_states=physical, environment=env,
        ))
        minute = end_minute
    rows.extend(activity_rows)

    # Ongoing label at the end of the day
    rows.append(_label(_new_id(rng), at(23 * 60), None, tz_offset_minutes,
                       updated_at_ms=at(23 * 60 + 1), activity="resting",
                       physical_states=["tired"]))

    # Edge case: overlapping emotion-only label (30 min, starting mid-day)
    overlap_start = int(rng.integers(9 * 60, 20 * 60))
    rows.append(_label(_new_id(rng), at(overlap_start), at(overlap_start + 30), tz_offset_minutes,
                       updated_at_ms=at(overlap_start + 35), emotions={"stressed": 0.7},
                       note="sudden stress"))

    # Edge case: correction. The original row had the wrong activity;
    # the true activity row stays in place with a newer updated_at_utc.
    target = activity_rows[int(rng.integers(len(activity_rows)))]
    wrong = "watching_tv" if target["primary_activity"] != "watching_tv" else "resting"
    original = {**target, "primary_activity": wrong,
                "updated_at_utc": target["updated_at_utc"] - 60 * MS_PER_MIN}
    target["source"] = "manual"
    target["note"] = f"corrected from {wrong}"
    rows.append(original)

    # Edge case: deleted label (mistaken "party", then tombstone)
    mistake_start = int(rng.integers(8 * 60, 21 * 60))
    mistake = _label(_new_id(rng), at(mistake_start), at(mistake_start + 20), tz_offset_minutes,
                     updated_at_ms=at(mistake_start + 25), activity="party")
    rows.append(mistake)
    rows.append({**mistake, "updated_at_utc": mistake["updated_at_utc"] + 30 * MS_PER_MIN,
                 "is_deleted": True})

    rows.sort(key=lambda r: (r["start_time_utc"], r["updated_at_utc"]))
    labels = _labels_table(rows)

    interval_ms = interval_s * 1000
    n_steps = (day_end - day_start) // interval_ms
    sensors = _sensors_from_labels(rng, resolve_labels(labels), day_start,
                                   n_steps, interval_ms, device_id)
    return sensors, labels
