"""Plot metric trajectories and final metrics across a numeric sweep."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from experiments.plotting.data import RunData, load_runs


def _category_key(value: object) -> tuple[int, object]:
    try:
        return 0, float(value)
    except (TypeError, ValueError):
        return 1, str(value)


def trajectory_x(run: RunData, axis: str) -> list[float]:
    """Return optimizer steps or normalized epoch positions for a run."""
    if axis == "steps":
        return run.steps
    try:
        total_steps = float(run.config.get("total_steps", 0))
        num_epochs = float(run.config.get("num_epochs", 1))
    except (TypeError, ValueError):
        total_steps, num_epochs = 0, 0
    if not np.isfinite(total_steps) or total_steps <= 0:
        raise ValueError(f"Run {run.name!r} is missing a positive total_steps value.")
    if not np.isfinite(num_epochs) or num_epochs <= 0:
        raise ValueError(f"Run {run.name!r} is missing a positive num_epochs value.")
    steps_per_epoch = total_steps / num_epochs
    return [(step + 1) / steps_per_epoch for step in run.steps]


def plot_sweep(
    runs: list[RunData],
    *,
    parameter: str,
    group_by: str | None,
    metric: str,
    output: Path,
    xscale: str = "linear",
    x_axis: str = "steps",
) -> Path:
    """Plot trajectories and final metrics, optionally grouped by another config."""
    grouped: dict[tuple[float, object], list[RunData]] = {}
    for run in runs:
        value = run.config.get(parameter)
        if (
            run.state != "finished"
            or value is None
            or not run.steps
            or len(run.steps) != len(run.values)
        ):
            continue
        try:
            x = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(x):
            category = run.config.get(group_by) if group_by else None
            grouped.setdefault((x, category), []).append(run)

    if not grouped:
        raise ValueError(
            f"No finished runs with numeric {parameter!r} and {metric!r} history."
        )

    x_values = sorted({x for x, _ in grouped})
    if xscale == "log" and x_values[0] <= 0:
        raise ValueError("A logarithmic x-axis requires positive parameter values.")
    trajectory_axis = x_axis
    categories = sorted({category for _, category in grouped}, key=_category_key)
    markers = ("o", "s", "^", "D", "v", "P", "X")
    marker_by_category = {
        category: markers[index % len(markers)]
        for index, category in enumerate(categories)
    }
    if group_by:
        fig = plt.figure(figsize=(max(10, 3.5 * len(categories)), 7))
        grid = fig.add_gridspec(
            2,
            len(categories),
            height_ratios=(1, 1),
            left=0.08,
            right=0.88,
            top=0.92,
            bottom=0.2,
            hspace=0.42,
            wspace=0.28,
        )
        curve_axes = [fig.add_subplot(grid[0, 0])]
        curve_axes.extend(
            fig.add_subplot(grid[0, index], sharey=curve_axes[0])
            for index in range(1, len(categories))
        )
        final_ax = fig.add_subplot(grid[1, :])
        colorbar_bounds = (0.92, 0.24, 0.018, 0.64)
        legend_y = 0.055
    else:
        fig, (curve_ax, final_ax) = plt.subplots(
            1,
            2,
            figsize=(10, 4.8),
            gridspec_kw={"width_ratios": [1.35, 1]},
        )
        fig.subplots_adjust(left=0.08, right=0.88, top=0.9, bottom=0.2, wspace=0.25)
        curve_axes = [curve_ax]
        colorbar_bounds = (0.92, 0.18, 0.018, 0.72)
        legend_y = 0.055
    low, high = x_values[0], x_values[-1]
    if low == high:
        low, high = (
            (low * 0.9, high * 1.1)
            if xscale == "log"
            else (low - 0.5, high + 0.5)
        )
    norm = (
        mpl.colors.LogNorm(low, high)
        if xscale == "log"
        else mpl.colors.Normalize(low, high)
    )
    cmap = plt.get_cmap("magma")
    color_by_value = {value: cmap(norm(value)) for value in x_values}
    final_by_category: dict[object, list[tuple[float, float, float]]] = {
        category: [] for category in categories
    }

    for (value, category), group in grouped.items():
        color = color_by_value[value]
        curve_ax = curve_axes[categories.index(category)] if group_by else curve_axes[0]
        for run in group:
            steps = trajectory_x(run, trajectory_axis)
            curve_ax.plot(
                steps, run.values, color=color, alpha=0.18, linewidth=1
            )

        x_by_run = [trajectory_x(run, trajectory_axis) for run in group]
        start = max(min(x) for x in x_by_run)
        end = min(max(x) for x in x_by_run)
        grid = sorted(
            {x for steps in x_by_run for x in steps if start <= x <= end}
        )
        if grid:
            trajectories = np.array(
                [
                    np.interp(grid, steps, run.values)
                    for steps, run in zip(x_by_run, group, strict=True)
                ]
            )
            center = trajectories.mean(axis=0)
            spread = trajectories.std(axis=0, ddof=1) if len(group) > 1 else 0
            curve_ax.plot(grid, center, color=color, linewidth=2)
            curve_ax.fill_between(
                grid, center - spread, center + spread, color=color, alpha=0.16
            )

        scores = [float(run.values[-1]) for run in group if run.values]
        if scores:
            final_by_category[category].append(
                (
                    value,
                    float(np.mean(scores)),
                    float(np.std(scores, ddof=1)) if len(scores) > 1 else 0,
                )
            )

    for index, curve_ax in enumerate(curve_axes):
        curve_ax.set_xlabel("Epoch" if trajectory_axis == "epochs" else "Optimizer step")
        curve_ax.set_ylabel(metric.replace("_", " ").title() if index == 0 else "")
        curve_ax.set_title(
            f"{group_by.replace('_', ' ').title()}: {categories[index]}"
            if group_by
            else "Loss trajectories"
        )
        curve_ax.grid(True, linestyle=":", alpha=0.35)

    curve_axes[0].legend(
        handles=[
            mpl.lines.Line2D([], [], color=color_by_value[value], label=f"{value:g}")
            for value in x_values
        ],
        title=parameter.replace("_", " ").title(),
        frameon=True,
        loc="upper right",
    )

    final_ax.set_xscale(xscale)
    all_final = []
    for category in categories:
        points = sorted(final_by_category[category])
        if not points:
            continue
        xs, means, spreads = map(list, zip(*points, strict=True))
        final_ax.plot(xs, means, color="#888888", linewidth=1.5, alpha=0.65)
        final_ax.errorbar(
            xs, means, yerr=spreads, fmt="none", ecolor="#555555", capsize=3
        )
        final_ax.scatter(
            xs, means, c=xs, cmap=cmap, norm=norm,
            marker=marker_by_category[category], s=85,
            edgecolors="#222222", linewidths=0.7, zorder=3,
        )
        all_final.extend((x, mean, category) for x, mean in zip(xs, means, strict=True))

    best_value, best_loss, best_category = min(all_final, key=lambda point: point[1])
    best_label = f"best: {parameter}={best_value:g}"
    if group_by:
        best_label += f", {group_by}={best_category}"
    final_ax.scatter(
        [best_value],
        [best_loss],
        s=145,
        facecolors="none",
        edgecolors="#e74c3c",
        linewidths=2,
        zorder=4,
        label=best_label,
    )
    legend_handles = [
        mpl.lines.Line2D(
            [], [], marker=marker_by_category[category], linestyle="none",
            markerfacecolor="#999999", markeredgecolor="#333333", label=str(category),
        )
        for category in categories
    ] if group_by else []
    legend_handles.append(
        mpl.lines.Line2D(
            [], [], marker="o", linestyle="none", markerfacecolor="none",
            markeredgecolor="#e74c3c", markeredgewidth=2,
            label=best_label,
        )
    )
    fig.legend(
        handles=legend_handles,
        title=group_by.replace("_", " ").title() if group_by else None,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=len(legend_handles),
    )
    final_ax.set_xlabel(parameter.replace("_", " ").title())
    final_ax.set_ylabel(metric.replace("_", " ").title())
    final_ax.set_title("Final loss")
    final_ax.grid(True, which="both", linestyle=":", alpha=0.35)
    colorbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=fig.add_axes(colorbar_bounds),
    )
    colorbar.set_label(parameter.replace("_", " ").title())
    colorbar.ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(x_values))
    colorbar.ax.yaxis.set_major_formatter(
        mpl.ticker.FixedFormatter([f"{value:g}" for value in x_values])
    )
    colorbar.minorticks_off()

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tag", action="append", required=True, help="W&B tag; repeat to combine tags"
    )
    parser.add_argument("--parameter", required=True, help="Numeric W&B config field")
    parser.add_argument("--group-by", help="Config field to keep as separate series")
    parser.add_argument("--metric", default="val_loss")
    parser.add_argument("--xscale", choices=("linear", "log"), default="log")
    parser.add_argument(
        "--x-axis",
        choices=("steps", "epochs"),
        default="steps",
        help="Unit for the loss-trajectory x-axis",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="PNG output path",
    )
    args = parser.parse_args()
    output = args.output or Path("experiments/plots") / f"{'-'.join(args.tag)}.png"
    plot_path = plot_sweep(
        load_runs(args.tag, metric=args.metric),
        parameter=args.parameter,
        group_by=args.group_by,
        metric=args.metric,
        output=output,
        xscale=args.xscale,
        x_axis=args.x_axis,
    )
    group_label = f", grouped by {args.group_by}" if args.group_by else ""
    print(f"{' + '.join(args.tag)} ({args.parameter}{group_label}): {plot_path.resolve()}")


if __name__ == "__main__":
    main()
