from pendulum import datetime
from airflow.sdk import dag, task

import os
import numpy as np
import pandas as pd
from typing import Dict, List
from dotenv import load_dotenv

from include.src.inference import batch_predict_and_save
from include.src.preprocessing import DataPreprocessor

load_dotenv("include/.env")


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
    def preprocess(df: pd.DataFrame) -> Dict[str, List]:
        preprocessor = DataPreprocessor.load()
        inputs = preprocessor.transform(df)
        return {"ids": df["Id"].tolist(), "inputs": inputs.tolist()}

    @task
    def test_model(submission_ids, inputs: List) -> None:
        inputs = np.array(inputs)
        batch_predict_and_save(model_uri=os.environ["MODEL_URI"],
                               ids=submission_ids,
                               test_inputs=inputs,
                               output_path=os.environ["SUBMISSION_PATH"])


    data = load_data(source_data_path=os.environ["TEST_DATA_PATH"])
    test_inputs = preprocess(data)
    test_model(submission_ids=test_inputs["ids"], inputs=test_inputs["inputs"])


testing_pipeline()