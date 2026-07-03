import os
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock
from include.src.inference import batch_predict_and_save


@patch("mlflow.pyfunc.load_model")
def test_batch_predict_and_save(mock_load_model, tmp_path):
    mock_model = MagicMock()

    # If the model predicts [1.0, 2.0], np.exp should yield [e^1, e^2]
    mock_model.predict.return_value = np.array([1.0, 2.0])
    mock_load_model.return_value = mock_model

    ids = np.array([101, 102])
    test_inputs = np.array([[10, 20], [30, 40]])

    # Use pytest's built-in tmp_path fixture so we don't write to real directories
    output_file = os.path.join(tmp_path, "test_submission.csv")

    # 2. Act: Run the function
    result_path = batch_predict_and_save(
        model_uri="models:/dummy_model/1",
        ids=ids,
        test_inputs=test_inputs,
        output_path=output_file
    )

    # 3. Assert: Verify the behavior
    mock_load_model.assert_called_once_with("models:/dummy_model/1")
    mock_model.predict.assert_called_once()

    assert os.path.exists(result_path)

    # Read the saved CSV and verify the math logic (np.exp) worked
    df = pd.read_csv(result_path)
    assert len(df) == 2
    assert "SalePrice" in df.columns
    assert np.isclose(df["SalePrice"].iloc[0], np.exp(1.0))