EXPERIMENT_KEY = "1b-lr-weight-decay"
LEARNING_RATES = (1e-3, 3e-3, 1e-2)
WEIGHT_DECAYS = (3e-2, 1e-1)


def build_runs():
    from train import TrainConfig

    return [
        TrainConfig(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            run_name_suffix=EXPERIMENT_KEY,
            wandb_tags=(EXPERIMENT_KEY,),
        )
        for weight_decay in WEIGHT_DECAYS
        for learning_rate in LEARNING_RATES
    ]


def main() -> None:
    from modal_train import launch_training_jobs

    launch_training_jobs(build_runs())


if __name__ == "__main__":
    main()
