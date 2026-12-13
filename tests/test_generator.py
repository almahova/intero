from datetime import date
from itertools import chain

import pyarrow.compute as pc
import pytest
import yaml

from config.schemas import LABEL_SCHEMA, SENSOR_SCHEMA
from src.simulation.generator import (
    CHANNELS,
    day_bounds_utc,
    generate_day,
    generate_fixed_dataset,
    resolve_labels,
)
from src.simulation.nightly import dummy_train, simulate_nightly_training

DAY = date(2026, 1, 5)

with open("config/labels_taxonomy.yaml", encoding="utf-8") as f:
    TAXONOMY = set(chain.from_iterable(yaml.safe_load(f).values()))


def _label_slugs(labels):
    slugs = set()
    for row in labels.to_pylist():
        if row["primary_activity"]:
            slugs.add(row["primary_activity"])
        if row["environment"]:
            slugs.add(row["environment"])
        slugs.update(row["physical_states"] or [])
        slugs.update(k for k, _ in row["emotions"] or [])
    return slugs


def _mean_hr(sensors, start, end):
    hr = sensors.filter(pc.equal(sensors["channel"], "heart_rate"))
    ts = hr["timestamp_utc"].to_numpy()
    return hr["value"].to_numpy()[(ts >= start) & (ts < end)].mean()


# --- Fixed dataset ----------------------------------------------------------
def test_fixed_dataset_shape_and_schema():
    sensors, labels = generate_fixed_dataset()
    assert sensors.num_rows == 600
    assert labels.num_rows == 4
    assert sensors.schema.equals(SENSOR_SCHEMA, check_metadata=True)
    assert labels.schema.equals(LABEL_SCHEMA, check_metadata=True)
    sensors.validate(full=True)
    labels.validate(full=True)
    assert set(sensors["channel"].to_pylist()) == set(CHANNELS)


def test_fixed_dataset_is_deterministic():
    a, b = generate_fixed_dataset(), generate_fixed_dataset()
    assert a[0].equals(b[0]) and a[1].equals(b[1])


def test_fixed_dataset_custom_size_and_bad_size():
    assert generate_fixed_dataset(n_rows=80)[0].num_rows == 80
    with pytest.raises(ValueError):
        generate_fixed_dataset(n_rows=601)


def test_fixed_dataset_signal_follows_labels():
    sensors, labels = generate_fixed_dataset()
    by_activity = {r["primary_activity"]: r for r in labels.to_pylist()}
    sleep, interview = by_activity["sleeping"], by_activity["job_interview"]
    assert _mean_hr(sensors, interview["start_time_utc"], interview["end_time_utc"]) > \
        _mean_hr(sensors, sleep["start_time_utc"], sleep["end_time_utc"]) + 20


def test_fixed_dataset_slugs_in_taxonomy():
    assert _label_slugs(generate_fixed_dataset()[1]) <= TAXONOMY


# --- One simulated day ------------------------------------------------------
def test_day_schema_and_bounds():
    sensors, labels = generate_day(DAY)
    sensors.validate(full=True)
    labels.validate(full=True)
    assert sensors.schema.equals(SENSOR_SCHEMA, check_metadata=True)
    assert labels.schema.equals(LABEL_SCHEMA, check_metadata=True)
    start, end = day_bounds_utc(DAY)
    ts = sensors["timestamp_utc"].to_numpy()
    assert ts.min() == start and ts.max() < end
    assert sensors.num_rows == 24 * 60 * len(CHANNELS)


def test_day_is_reproducible_and_days_differ():
    assert generate_day(DAY)[1].equals(generate_day(DAY)[1])
    assert not generate_day(DAY)[1].equals(generate_day(date(2026, 1, 6))[1])


def test_day_contains_edge_cases():
    _, labels = generate_day(DAY)
    rows = labels.to_pylist()
    ids = [r["label_id"] for r in rows]
    assert any(r["end_time_utc"] is None for r in rows), "ongoing label"
    assert any(r["is_deleted"] for r in rows), "tombstone"
    assert any(ids.count(i) == 2 and not any(r["is_deleted"] for r in rows if r["label_id"] == i)
               for i in set(ids)), "corrected label"
    assert any(r["primary_activity"] is None and r["emotions"] for r in rows), "overlapping emotion label"


def test_day_slugs_in_taxonomy():
    assert _label_slugs(generate_day(DAY)[1]) <= TAXONOMY


def test_resolve_labels_drops_deleted_and_keeps_latest():
    _, labels = generate_day(DAY)
    resolved = resolve_labels(labels)
    assert len({r["label_id"] for r in resolved}) == len(resolved)
    assert not any(r["is_deleted"] for r in resolved)
    assert not any(r["primary_activity"] == "party" and r["end_time_utc"] - r["start_time_utc"]
                   == 20 * 60_000 for r in resolved)
    assert any((r["note"] or "").startswith("corrected from") for r in resolved)


# --- Nightly training simulation -------------------------------------------
def test_nightly_trains_once_per_day_on_that_day_only():
    seen = []

    def spy_train(day, sensors, labels):
        start, end = day_bounds_utc(day)
        ts = sensors["timestamp_utc"].to_numpy()
        assert ts.min() >= start and ts.max() < end
        seen.append(day)
        return day

    simulate_nightly_training(DAY, n_days=3, train_fn=spy_train)
    assert seen == [date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7)]


def test_dummy_train_output():
    result = dummy_train(DAY, *generate_day(DAY))
    assert result["sensor_rows"] == 5760
    assert result["mean_hr_by_activity"]["sleeping"] < 60
