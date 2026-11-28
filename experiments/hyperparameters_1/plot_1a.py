"""Plot the Part 1a one-hyperparameter sweeps."""

from pathlib import Path

from experiments.plotting.data import load_runs
from experiments.plotting.sweep import plot_sweep

SWEEPS = (
    ("1a-lr", "learning_rate", "steps"),
    ("1a-batch-size", "batch_size", "epochs"),
    ("1a-warmup", "warmup_percent", "steps"),
    ("1a-weight-decay", "weight_decay", "steps"),
)


def main() -> None:
    for tag, parameter, x_axis in SWEEPS:
        output = Path("experiments/plots/part_1/1a") / f"{tag}.png"
        plot_path = plot_sweep(
            load_runs(tag),
            parameter=parameter,
            group_by=None,
            metric="val_loss",
            output=output,
            xscale="log",
            x_axis=x_axis,
        )
        print(f"{tag}: {plot_path.resolve()}")


if __name__ == "__main__":
    main()
