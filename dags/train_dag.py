from pendulum import datetime
from airflow.sdk import dag, task

import os
import numpy as np
import pandas as pd
from sklearn.svm import SVR
from dotenv import load_dotenv

from include.src.train import train
from include.src.preprocessing import DataPreprocessor
from include.src.mlflow_utils import run_mlflow_tracking

load_dotenv()


@dag(
    start_date=datetime(2025, 4, 22),
    schedule="@daily",
    default_args={"owner": "Vlad", "retries": 1},
    tags=["ml_pipeline_prod"],
    catchup=False
)
def training_pipeline():

    @task
    def run_ml_lifecycle(source_data_path:str, mlflow_tracking:bool=False, init_preprocessor:bool=False) -> dict:
        """
        Combines data loading, preprocessing, training, and mlflow tracking into a single
        isolated task context to avoid XCom database bloat and serialization issues.
        """

        # Load Data
        df = pd.read_csv(source_data_path)

        # Preprocess Data
        if init_preprocessor:
            preprocessor = DataPreprocessor(var_threshold=0.001405)
            preprocessor.fit(df)
        else:
            preprocessor = DataPreprocessor.load()

        inputs, labels = preprocessor.transform(df, split=True)

        # Initialize Model
        model = SVR(kernel="rbf", C=10.436398, gamma="auto", epsilon=0.019358)

        train_config = {
            "model": model,
            "train_inputs": inputs,
            "train_labels": labels,
            "plot": True,
            "save_plot": True
        }

        # Train Model
        train_metrics, val_metrics = train(**train_config)

        # MLflow Tracking
        tags = {
            "Model": model.__class__.__name__,
            "DatasetVersion": "V4",
            "PreprocessVersion": "V4"
        }

        if mlflow_tracking:
            run_mlflow_tracking(
                model=model,
                preprocessor=preprocessor,
                model_name=tags["Model"],
                inputs=inputs,
                tracking_uri=os.environ["MLFLOW_TRACKING_URI"],
                experiment_name=tags["Model"],
                run_name=f"Run: DatasetVersion {tags['DatasetVersion']}, Preprocessing {tags['PreprocessVersion']}",
                tags=tags,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                plot_path="plot.png"
        )

        # JSON-serializable metadata for Airflow logging
        return {
            "status": "success",
            "model_type": tags["Model"],
            "dataset_version": tags["DatasetVersion"],
            "train_score": float(train_metrics) if isinstance(train_metrics, (int, float, np.number)) else None
        }

    # Execute the unified pipeline task
    pipeline_summary = run_ml_lifecycle(source_data_path=os.environ["TRAIN_DATA_PATH"],
                                        mlflow_tracking=True,
                                        init_preprocessor=True)


training_pipeline()