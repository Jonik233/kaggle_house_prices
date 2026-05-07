from pendulum import datetime
from airflow.sdk import dag, task

import numpy as np
import pandas as pd
from typing import Dict, List
from dotenv import dotenv_values

from include.src.test import kaggle_test
from include.src.config import ENV_FILE_PATH
from include.src.preprocessing import DataPreprocessor

env_config = dotenv_values(ENV_FILE_PATH)


@dag(
    start_date=datetime(2025, 4, 22),
    schedule="@daily",
    default_args={"owner": "Vlad", "retries": 1},
    tags=["test_pipeline_prod"],
    catchup=False
)
def testing_pipeline():

    @task
    def load_data(source_data_path: str) -> pd.DataFrame:
        df = pd.read_csv(source_data_path)
        return df

    @task
    def preprocess(df: pd.DataFrame, preprocessor_path: str) -> Dict[str, List]:
        preprocessor = DataPreprocessor.load(preprocessor_path)
        inputs = preprocessor.transform(df)
        return {"ids": df["Id"].tolist(), "inputs": inputs.tolist()}

    @task
    def test_model(submission_ids, inputs: List, env_vars: dict) -> None:
        inputs = np.array(inputs)
        kaggle_test(submission_ids, inputs, env_vars)

    data = load_data(source_data_path=env_config["TEST_DATA_PATH"])
    test_inputs = preprocess(data, preprocessor_path=env_config["PREPROCESSOR_PATH"])
    test_model(submission_ids=test_inputs["ids"], inputs=test_inputs["inputs"], env_vars=env_config)


testing_pipeline()