import mlflow
import numpy as np
import pandas as pd


def batch_predict_and_save(model_uri: str, ids: np.ndarray, test_inputs: np.ndarray, output_path: str) -> str:
    """
    Runs trained model on test data and saves results to a specified path.
    """
    test_inputs = test_inputs.astype(np.float32)

    # Load model via URI passed as an argument, not hardcoded inside the function
    model = mlflow.pyfunc.load_model(f"models:/{model_uri}")

    # Making predictions on test data
    log_prediction = model.predict(test_inputs)
    prediction = np.exp(log_prediction)

    # Saving results
    submission_data = {"Id": ids, "SalePrice": prediction}
    df = pd.DataFrame(submission_data)
    df.to_csv(output_path, index=False)

    return output_path