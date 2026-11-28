"""Plot the Part 1b two-hyperparameter grids."""

from pathlib import Path

from experiments.plotting.data import load_runs
from experiments.plotting.grid import plot_grid
from experiments.plotting.sweep import plot_sweep

GRIDS = (
    ("1b-lr-batch-size", "learning_rate", "batch_size"),
    ("1b-lr-warmup", "learning_rate", "warmup_percent"),
    ("1b-lr-weight-decay", "learning_rate", "weight_decay"),
)


def main() -> None:
    for tag, x_parameter, y_parameter in GRIDS:
        runs = load_runs(tag)
        output_dir = Path("experiments/plots/part_1/1b")
        plot_path = plot_grid(
            runs,
            x_parameter=x_parameter,
            y_parameter=y_parameter,
            metric="val_loss",
            output=output_dir / f"{tag}-grid.png",
        )
        sweep_path = plot_sweep(
            runs,
            parameter=x_parameter,
            group_by=y_parameter,
            metric="val_loss",
            output=output_dir / f"{tag}-sweep.png",
            xscale="log" if x_parameter == "learning_rate" else "linear",
            x_axis="epochs" if y_parameter == "batch_size" else "steps",
        )
        print(f"{tag} grid: {plot_path.resolve()}")
        print(f"{tag} sweep: {sweep_path.resolve()}")


if __name__ == "__main__":
    main()
