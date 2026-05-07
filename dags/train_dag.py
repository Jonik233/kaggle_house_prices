from pendulum import datetime
from airflow.sdk import dag, task

import numpy as np
import pandas as pd
from typing import Dict
from dotenv import dotenv_values
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet

from include.src.train import train
from include.src.config import ENV_FILE_PATH
from include.src.preprocessing import DataPreprocessor

env_config = dotenv_values(ENV_FILE_PATH)


@dag(
    start_date=datetime(2025, 4, 22),
    schedule="@daily",
    default_args={"owner": "Vlad", "retries": 1},
    tags=["ml_pipeline_prod"],
    catchup=False
)
def training_pipeline():

    @task
    def load_data(source_data_path: str) -> pd.DataFrame:
        df = pd.read_csv(source_data_path)
        return df

    @task
    def preprocess(df: pd.DataFrame, preprocessor_path: str) -> Dict[str, np.ndarray]:
        try:
            preprocessor = DataPreprocessor.load(preprocessor_path)
        except FileNotFoundError:
            preprocessor = DataPreprocessor(preprocessor_path, var_threshold=0.001)
            preprocessor.fit(df)

        inputs, labels = preprocessor.transform(df, split=True)
        return {"inputs": inputs.tolist(), "labels": labels.tolist()}

    @task
    def train_model(train_data: Dict[str, np.ndarray], env_vars: dict) -> None:

        inputs = np.array(train_data["inputs"])
        labels = np.array(train_data["labels"])

        train_config = {
            "model": ElasticNet(alpha=0.1, l1_ratio=0.2, random_state=42),
            "env_config": env_vars,
            "train_inputs": inputs,
            "train_labels": labels,
            "plot": True,
            "mlflow_tracking": False
        }

        train(**train_config)


    data = load_data(source_data_path=env_config["TRAIN_DATA_PATH"])
    preprocessed_data = preprocess(data, preprocessor_path=env_config["PREPROCESSOR_PATH"])
    train_model(preprocessed_data, env_vars=env_config)


training_pipeline()