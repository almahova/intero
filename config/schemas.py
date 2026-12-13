"""Central place for all Parquet schemas used in Intero.

Sensor data and labels are stored as two separate streams (see CLAUDE.md),
but both schemas are defined here so everything lives in one place.
Field names never collide between the two schemas.

Nullability rule:
- Required (nullable=False): identity, time, and fields filled automatically
  by sensors or the system.
- Optional (nullable=True): everything the user enters manually.
"""

import pyarrow as pa

SCHEMA_VERSION = "1"

# Single time format for every timestamp in every schema:
# Unix epoch milliseconds, UTC, int64. All *_utc fields use this type.
TIMESTAMP_TYPE = pa.int64()

# ---------------------------------------------------------------------------
# Sensor stream: long format, one row per measurement.
# Sensor-agnostic: a new sensor only adds new channel values, never new columns.
# Everything here comes in automatically, so every field is required.
# ---------------------------------------------------------------------------
SENSOR_SCHEMA = pa.schema(
    [
        pa.field("timestamp_utc", TIMESTAMP_TYPE, nullable=False),   # Measurement timestamp in ms
        pa.field("device_id", pa.string(), nullable=False),      # e.g., "polar_h10_01"
        pa.field("channel", pa.string(), nullable=False),        # e.g., "heart_rate", "eda", "skin_temp"
        pa.field("value", pa.float64(), nullable=False),
    ],
    metadata={"stream": "sensors", "schema_version": SCHEMA_VERSION},
)

# ---------------------------------------------------------------------------
# Label stream: one row per label version (append-only).
# Corrections and deletions are written as new rows with the same label_id
# and a newer updated_at_utc; the newest row per label_id wins.
# ---------------------------------------------------------------------------
LABEL_SCHEMA = pa.schema(
    [
        # 1. Identity & Time (required)
        pa.field("label_id", pa.string(), nullable=False),               # UUID, shared by all versions of one label
        pa.field("start_time_utc", TIMESTAMP_TYPE, nullable=False),          # Start timestamp in ms
        pa.field("end_time_utc", TIMESTAMP_TYPE, nullable=True),             # End timestamp in ms (null if ongoing)
        pa.field("tz_offset_minutes", pa.int16(), nullable=False),       # Local UTC offset at start, e.g., 120 for UTC+2

        # 2. Context & State (user-entered, optional; values from labels_taxonomy.yaml)
        pa.field("primary_activity", pa.string(), nullable=True),        # e.g., "driving_car", "job_interview"
        pa.field("sub_activities", pa.list_(pa.string()), nullable=True),  # e.g., ["abroad", "traveling"]
        pa.field("physical_states", pa.list_(pa.string()), nullable=True),  # e.g., ["tired", "post_workout"]
        pa.field("environment", pa.string(), nullable=True),             # e.g., "quiet_place", "shopping_mall"

        # 3. Emotions & Affect (user-entered, optional)
        # Maps emotion slug -> intensity 0.0 to 1.0 (e.g., {"excited": 0.9, "stage_fright": 0.4})
        pa.field("emotions", pa.map_(pa.string(), pa.float32()), nullable=True),
        pa.field("arousal", pa.float32(), nullable=True),                # -1.0 (calm) to +1.0 (activated)
        pa.field("valence", pa.float32(), nullable=True),                # -1.0 (unpleasant) to +1.0 (pleasant)
        pa.field("note", pa.string(), nullable=True),

        # 4. Versioning & Feedback Loop (system-set, required)
        pa.field("source", pa.string(), nullable=False),                 # "manual", "model_confirmed", "model_corrected"
        pa.field("updated_at_utc", TIMESTAMP_TYPE, nullable=False),          # Version timestamp in ms
        pa.field("is_deleted", pa.bool_(), nullable=False),              # True = tombstone, label is deleted
    ],
    metadata={"stream": "labels", "schema_version": SCHEMA_VERSION},
)
