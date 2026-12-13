"""Nightly training simulation.

Each simulated night, the training step receives only that day's data
(sensors + labels), the same way the real pipeline will run.

train_fn is the hook where the real model will plug in later. The default
dummy_train is a stand-in "model": mean heart rate per activity.

Run the demo:  .venv/Scripts/python -m src.simulation.nightly
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from src.simulation.generator import generate_day, generate_fixed_dataset, resolve_labels

TrainFn = Callable[[date, pa.Table, pa.Table], Any]


def dummy_train(day: date, sensors: pa.Table, labels: pa.Table) -> dict:
    """Placeholder model: mean heart rate per primary_activity for that day."""
    hr = sensors.filter(pc.equal(sensors["channel"], "heart_rate"))
    ts = hr["timestamp_utc"].to_numpy()
    values = hr["value"].to_numpy()

    mean_hr: dict[str, float] = {}
    for lab in resolve_labels(labels):
        if not lab["primary_activity"]:
            continue
        end = lab["end_time_utc"] if lab["end_time_utc"] is not None else ts.max() + 1
        mask = (ts >= lab["start_time_utc"]) & (ts < end)
        if mask.any():
            mean_hr.setdefault(lab["primary_activity"], []).append(values[mask])
    return {
        "day": day.isoformat(),
        "sensor_rows": sensors.num_rows,
        "label_rows": labels.num_rows,
        "mean_hr_by_activity": {k: round(float(np.concatenate(v).mean()), 1)
                                for k, v in sorted(mean_hr.items())},
    }


def simulate_nightly_training(
    start: date,
    n_days: int,
    train_fn: TrainFn = dummy_train,
    **generate_kwargs,
) -> list[Any]:
    """For each day: generate that day's data, then 'train' on it at night."""
    results = []
    for i in range(n_days):
        day = start + timedelta(days=i)
        sensors, labels = generate_day(day, **generate_kwargs)
        results.append(train_fn(day, sensors, labels))
    return results


if __name__ == "__main__":
    sensors, labels = generate_fixed_dataset()
    print(f"Fixed dataset: {sensors.num_rows} sensor rows, {labels.num_rows} labels")
    print(sensors.slice(0, 8).to_pandas().to_string(index=False), "\n")

    for result in simulate_nightly_training(date(2026, 1, 5), n_days=3):
        print(f"Night of {result['day']}: trained on {result['sensor_rows']} sensor rows, "
              f"{result['label_rows']} label rows")
        for activity, hr in result["mean_hr_by_activity"].items():
            print(f"    {activity:<14} mean HR {hr}")
