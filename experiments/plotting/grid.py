"""Plot a metric over a two-hyperparameter grid."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.plotting.data import RunData, load_runs


def _number(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _grid_values(
    runs: list[RunData], x_parameter: str, y_parameter: str
) -> tuple[list[float], list[float], dict[tuple[float, float], list[float]]]:
    cells: dict[tuple[float, float], list[float]] = {}
    for run in runs:
        if run.state != "finished" or not run.values:
            continue
        x, y, metric = (
            _number(run.config.get(x_parameter)),
            _number(run.config.get(y_parameter)),
            _number(run.values[-1]),
        )
        if x is not None and y is not None and metric is not None:
            cells.setdefault((x, y), []).append(metric)

    if not cells:
        raise ValueError("No finished runs found with both hyperparameters and metric history.")
    return sorted({x for x, _ in cells}), sorted({y for _, y in cells}), cells


def _cell_label(values: list[float]) -> str:
    mean = float(np.mean(values))
    if len(values) == 1:
        return f"{mean:.3f}"
    return f"{mean:.3f}\n±{np.std(values, ddof=1):.3f}"


def plot_grid(
    runs: list[RunData],
    *,
    x_parameter: str,
    y_parameter: str,
    metric: str,
    output: Path,
) -> Path:
    """Plot mean final metric for each observed hyperparameter pair."""
    x_values, y_values, cells = _grid_values(runs, x_parameter, y_parameter)
    matrix = np.full((len(y_values), len(x_values)), np.nan)
    for (x, y), values in cells.items():
        matrix[y_values.index(y), x_values.index(x)] = np.mean(values)

    fig, ax = plt.subplots(
        figsize=(max(5, len(x_values) * 1.1), max(4, len(y_values) * 0.8)),
        constrained_layout=True,
    )
    image = ax.imshow(matrix, origin="upper", aspect="auto", cmap="YlGnBu")
    fig.colorbar(image, ax=ax, label=metric.replace("_", " ").title())
    ax.set_xticks(range(len(x_values)), [f"{value:g}" for value in x_values])
    ax.set_yticks(range(len(y_values)), [f"{value:g}" for value in y_values])
    ax.set_xlabel(x_parameter.replace("_", " ").title())
    ax.set_ylabel(y_parameter.replace("_", " ").title())
    best = min(cells, key=lambda pair: float(np.mean(cells[pair])))
    ax.set_title(
        f"{metric.replace('_', ' ').title()} by hyperparameter\n"
        f"Best: {x_parameter}={best[0]:g}, {y_parameter}={best[1]:g}"
    )
    for (x, y), values in cells.items():
        col, row = x_values.index(x), y_values.index(y)
        color = image.cmap(image.norm(np.mean(values)))
        luminance = sum(weight * channel for weight, channel in zip((0.299, 0.587, 0.114), color))
        ax.text(
            col,
            row,
            _cell_label(values),
            ha="center",
            va="center",
            fontsize=16,
            color="black" if luminance > 0.55 else "white",
        )
    ax.scatter(
        [x_values.index(best[0])],
        [y_values.index(best[1])],
        marker="*",
        s=1800,
        color="#e74c3c",
        edgecolors="#333333",
        linewidths=0.6,
        alpha=0.4,
        zorder=2,
    )
    ax.set_xticks(np.arange(-0.5, len(x_values), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(y_values), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", action="append", required=True, help="W&B tag; repeat to combine tags")
    parser.add_argument("--x-parameter", required=True, help="Numeric config field for columns")
    parser.add_argument("--y-parameter", required=True, help="Numeric config field for rows")
    parser.add_argument("--metric", default="val_loss")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    output = args.output or Path("experiments/plots") / (
        f"{'-'.join(args.tag)}-{args.x_parameter}-{args.y_parameter}.png"
    )
    path = plot_grid(
        load_runs(args.tag, metric=args.metric),
        x_parameter=args.x_parameter,
        y_parameter=args.y_parameter,
        metric=args.metric,
        output=output,
    )
    print(f"{args.x_parameter} × {args.y_parameter}: {path.resolve()}")


if __name__ == "__main__":
    main()
