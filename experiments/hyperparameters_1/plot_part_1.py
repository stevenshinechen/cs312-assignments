"""Generate all Part 1 plots."""

from experiments.hyperparameters_1 import plot_1a, plot_1b, plot_1c


def main() -> None:
    plot_1a.main()
    plot_1b.main()
    plot_1c.main()


if __name__ == "__main__":
    main()
