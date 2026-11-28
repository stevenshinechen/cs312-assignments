EXPERIMENT_KEY = "1c-lr-schedule-lr"
LEARNING_RATES = (1e-3, 3e-3, 1e-2)
LR_SCHEDULES = ("cos", "constant", "wsd0.1")


def build_runs():
    from train import TrainConfig

    return [
        TrainConfig(
            learning_rate=learning_rate,
            lr_schedule=lr_schedule,
            run_name_suffix=EXPERIMENT_KEY,
            wandb_tags=(EXPERIMENT_KEY,),
        )
        for lr_schedule in LR_SCHEDULES
        for learning_rate in LEARNING_RATES
    ]


def main() -> None:
    from modal_train import launch_training_jobs

    launch_training_jobs(build_runs())


if __name__ == "__main__":
    main()
