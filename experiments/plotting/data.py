"""Load tagged W&B runs for experiment plots."""

from dataclasses import dataclass

import wandb

from utils import WANDB_ENTITY, WANDB_PROJECT

STEP_METRIC = "optimizer_step"


@dataclass(frozen=True)
class RunData:
    name: str
    config: dict
    state: str
    url: str
    steps: list[float]
    values: list[float]


def _fetch_tagged_runs(tags: list[str]):
    project = f"{WANDB_ENTITY}/{WANDB_PROJECT}" if WANDB_ENTITY else WANDB_PROJECT
    return wandb.Api().runs(project, filters={"tags": {"$in": tags}})


def _metric_points(run, metric: str) -> tuple[list[float], list[float]]:
    points = [
        (row[STEP_METRIC], row[metric])
        for row in run.scan_history(keys=[STEP_METRIC, metric])
        if row.get(STEP_METRIC) is not None and row.get(metric) is not None
    ]
    steps, values = zip(*points) if points else ((), ())
    return [float(step) for step in steps], [float(value) for value in values]


def _to_run_data(run, metric: str) -> RunData:
    steps, values = _metric_points(run, metric)
    return RunData(
        name=run.name or run.id,
        config=dict(run.config or {}),
        state=run.state or "unknown",
        url=run.url or "",
        steps=steps,
        values=values,
    )


def load_runs(tags: str | list[str], metric: str = "val_loss") -> list[RunData]:
    """Return runs matching one or more tags."""
    tags = [tags] if isinstance(tags, str) else tags
    return [_to_run_data(run, metric) for run in _fetch_tagged_runs(tags)]
