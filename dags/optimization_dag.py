from pendulum import datetime
from airflow.sdk import dag, task

import optuna
import pandas as pd
from dotenv import dotenv_values

from include.src.config import ENV_FILE_PATH
from include.src.optimization import ml_objective

env_config = dotenv_values(ENV_FILE_PATH)


@dag(
    start_date=datetime(2025, 4, 22),
    schedule="@daily",
    default_args={"owner": "Vlad", "retries": 1},
    tags=["optimization_prod"],
    catchup=False
)
def optimization_pipeline():

    @task
    def load_data(source_data_path: str) -> pd.DataFrame:
        df = pd.read_csv(source_data_path)
        return df

    @task
    def start_optimization(df: pd.DataFrame, results_save_path: str) -> None:

        func = lambda trial: ml_objective(trial, df)
        study = optuna.create_study(
            direction="minimize", pruner=optuna.pruners.HyperbandPruner()
        )

        try:
            study.optimize(func, n_trials=1000, show_progress_bar=True)
        except KeyboardInterrupt:
            print("\nOptimization interrupted. Saving progress...")

        study_df = study.trials_dataframe()
        study_df.to_csv(results_save_path, index=False)

        print("\n\n" + "-" * 50)
        print(study.best_value)
        print(study.best_params)


    data = load_data(source_data_path=env_config["TRAIN_DATA_PATH"])
    start_optimization(data, results_save_path=env_config["OPTUNA_DATA_PATH"])


optimization_pipeline()