import os
import mlflow
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


def kaggle_test(ids, test_inputs) -> None:
    """
    Runs trained model on test data and saved results to submission file
    """
    test_inputs = test_inputs.astype(np.float32)

    model_id = os.environ["MODEL_ID"]
    model = mlflow.pyfunc.load_model(f"models:/{model_id}")

    # Making predictions on test data
    log_prediction = model.predict(test_inputs)
    prediction = np.exp(log_prediction)

    # Saving results to submission file
    submission_data = {"Id": ids, "SalePrice": prediction}
    df = pd.DataFrame(submission_data)
    df.to_csv("include/output/submission.csv", index=False)