EXPERIMENT_KEY = "1a-warmup"
WARMUP_PERCENTS = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1)


def build_runs():
    from train import TrainConfig

    return [
        TrainConfig(
            warmup_percent=warmup_percent,
            run_name_suffix=EXPERIMENT_KEY,
            wandb_tags=(EXPERIMENT_KEY,),
        )
        for warmup_percent in WARMUP_PERCENTS
    ]


def main() -> None:
    from modal_train import launch_training_jobs

    launch_training_jobs(build_runs())


if __name__ == "__main__":
    main()
