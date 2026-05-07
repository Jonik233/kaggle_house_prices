import joblib
import numpy as np
import pandas as pd


def kaggle_test(ids, test_inputs, env_config) -> None:
    """
    Runs trained model on test data and saved results to submission file
    :return: None
    """

    model = joblib.load(env_config["MODEL_DUMP_PATH"])

    # Making predictions on test data
    log_prediction = model.predict(test_inputs)
    prediction = np.exp(log_prediction)

    # Saving results to submission file
    submission_data = {"Id": ids, "SalePrice": prediction}
    df = pd.DataFrame(submission_data)
    df.to_csv("include/output/submission.csv", index=False)