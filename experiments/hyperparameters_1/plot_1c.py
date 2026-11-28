"""Plot the Part 1c learning-rate schedule experiments."""

from pathlib import Path

from experiments.hyperparameters_1.launch_1c_schedule_lr import LEARNING_RATES
from experiments.plotting.data import load_runs
from experiments.plotting.sweep import plot_sweep

SWEEPS = (
    (
        ("1a-lr", "1c-lr-schedule-lr"),
        "learning_rate",
        "lr_schedule",
        "1c-lr-schedule-lr",
        "steps",
    ),
    (
        ("1c-lr-schedule-batch-size",),
        "batch_size",
        "lr_schedule",
        "1c-lr-schedule-batch-size",
        "epochs",
    ),
)


def main() -> None:
    for tags, parameter, group_by, name, x_axis in SWEEPS:
        output = Path("experiments/plots/part_1/1c") / f"{name}.png"
        runs = load_runs(list(tags))
        if "1a-lr" in tags:
            rates = set(LEARNING_RATES)
            runs = [run for run in runs if run.config.get(parameter) in rates]
        plot_path = plot_sweep(
            runs,
            parameter=parameter,
            group_by=group_by,
            metric="val_loss",
            output=output,
            xscale="log" if parameter == "learning_rate" else "linear",
            x_axis=x_axis,
        )
        print(f"{name}: {plot_path.resolve()}")


if __name__ == "__main__":
    main()
