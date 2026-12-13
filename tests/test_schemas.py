import pyarrow as pa
import pytest

from config.schemas import LABEL_SCHEMA, SCHEMA_VERSION, SENSOR_SCHEMA, TIMESTAMP_TYPE


def test_no_field_name_collisions():
    assert not set(SENSOR_SCHEMA.names) & set(LABEL_SCHEMA.names)


@pytest.mark.parametrize("schema", [SENSOR_SCHEMA, LABEL_SCHEMA])
def test_schema_version_in_metadata(schema):
    assert schema.metadata[b"schema_version"] == SCHEMA_VERSION.encode()


def test_sensor_fields_all_required():
    assert all(not f.nullable for f in SENSOR_SCHEMA)


def test_label_required_fields():
    required = {f.name for f in LABEL_SCHEMA if not f.nullable}
    assert required == {
        "label_id", "start_time_utc", "tz_offset_minutes",
        "source", "updated_at_utc", "is_deleted",
    }


def test_minimal_label_row_is_valid():
    row = {
        "label_id": ["a1"], "start_time_utc": [1_700_000_000_000],
        "tz_offset_minutes": [120], "source": ["manual"],
        "updated_at_utc": [1_700_000_000_000], "is_deleted": [False],
    }
    for f in LABEL_SCHEMA:
        row.setdefault(f.name, [None])  # all user-entered fields left empty
    table = pa.Table.from_pydict(row, schema=LABEL_SCHEMA)
    table.validate(full=True)
    assert table.num_rows == 1


def test_label_missing_required_field_fails():
    with pytest.raises((pa.ArrowInvalid, KeyError, ValueError)):
        pa.Table.from_pydict({"label_id": ["a1"]}, schema=LABEL_SCHEMA)


def test_sensor_row_is_valid():
    table = pa.Table.from_pydict(
        {"timestamp_utc": [1, 2], "device_id": ["d1", "d1"],
         "channel": ["heart_rate", "heart_rate"], "value": [61.0, 62.5]},
        schema=SENSOR_SCHEMA,
    )
    table.validate(full=True)


def test_all_time_fields_share_one_format():
    time_fields = [f for s in (SENSOR_SCHEMA, LABEL_SCHEMA) for f in s if f.name.endswith("_utc")]
    assert len(time_fields) == 4
    assert all(f.type == TIMESTAMP_TYPE for f in time_fields)
