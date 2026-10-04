EXPERIMENT_KEY = "1b-lr-batch-size"
LEARNING_RATES = (1e-3, 3e-3, 1e-2)
BATCH_SIZES = (32, 64, 128)


def build_runs():
    from train import TrainConfig

    return [
        TrainConfig(
            learning_rate=learning_rate,
            batch_size=batch_size,
            run_name_suffix=EXPERIMENT_KEY,
            wandb_tags=(EXPERIMENT_KEY,),
        )
        for batch_size in BATCH_SIZES
        for learning_rate in LEARNING_RATES
    ]


def main() -> None:
    from modal_train import launch_training_jobs

    launch_training_jobs(build_runs())


if __name__ == "__main__":
    main()
