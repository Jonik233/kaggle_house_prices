import pytest
import numpy as np
from unittest.mock import patch, MagicMock, call
from include.src.mlflow_utils import run_mlflow_tracking


@pytest.fixture
def mock_tracking_data():
    return {
        "inputs": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "train_metrics": {"rmse": 0.15, "r2": 0.95},
        "val_metrics": {"rmse": 0.18, "r2": 0.91},
        "tags": {"model_type": "RandomForest", "env": "staging"},
        "plot_path": "/tmp/mock_plot.png",
        "artifact_path": "/tmp/mock_preprocessor.pkl"
    }


@patch("include.src.mlflow_utils.mlflow")
@patch("include.src.mlflow_utils.joblib.dump")
@patch("include.src.mlflow_utils.os.remove")
@patch("include.src.mlflow_utils.infer_signature")
def test_run_mlflow_tracking_execution(
        mock_infer_signature,
        mock_os_remove,
        mock_joblib_dump,
        mock_mlflow,
        monkeypatch,
        mock_tracking_data
):
    # Inject the environment variable for this test only
    monkeypatch.setenv("PREPROCESSOR_ARTIFACT_PATH", mock_tracking_data["artifact_path"])

    # Setup mock objects
    mock_model = MagicMock()
    mock_model.get_params.return_value = {"n_estimators": 100, "max_depth": 5}
    mock_model.predict.return_value = np.array([1, 0])

    mock_preprocessor = MagicMock()

    # Mock the return of infer_signature
    mock_infer_signature.return_value = "mocked_model_signature"

    # Execute
    run_mlflow_tracking(
        model=mock_model,
        preprocessor=mock_preprocessor,
        model_name="prod_model_v1",
        inputs=mock_tracking_data["inputs"],
        tracking_uri="sqlite:///mlflow.db",
        experiment_name="Model_Training_Pipeline",
        run_name="Run_Alpha",
        tags=mock_tracking_data["tags"],
        train_metrics=mock_tracking_data["train_metrics"],
        val_metrics=mock_tracking_data["val_metrics"],
        plot_path=mock_tracking_data["plot_path"]
    )

    # Assert Top-Level MLflow Configuration
    mock_mlflow.set_tracking_uri.assert_called_once_with("sqlite:///mlflow.db")
    mock_mlflow.set_experiment.assert_called_once_with("Model_Training_Pipeline")
    mock_mlflow.start_run.assert_called_once_with(run_name="Run_Alpha")

    # Assert internal MLflow logging (Inside the context manager)
    mock_mlflow.set_tags.assert_called_once_with(mock_tracking_data["tags"])

    # Verify metrics were logged. assert_has_calls is great for checking multiple calls to the same method
    mock_mlflow.log_metrics.assert_has_calls([
        call(mock_tracking_data["train_metrics"]),
        call(mock_tracking_data["val_metrics"])
    ])

    mock_mlflow.log_params.assert_called_once_with({"n_estimators": 100, "max_depth": 5})

    # Assert artifact handling and cleanup
    mock_joblib_dump.assert_called_once_with(mock_preprocessor, mock_tracking_data["artifact_path"])

    mock_mlflow.log_artifact.assert_has_calls([
        call(mock_tracking_data["plot_path"]),
        call(mock_tracking_data["artifact_path"])
    ])

    # Verify that the temporary files were actually deleted to prevent storage leaks
    mock_os_remove.assert_has_calls([
        call(mock_tracking_data["plot_path"]),
        call(mock_tracking_data["artifact_path"])
    ])

    # Assert Sklearn Model Logging
    mock_infer_signature.assert_called_once()
    mock_mlflow.sklearn.log_model.assert_called_once_with(
        sk_model=mock_model,
        name="prod_model_v1",
        signature="mocked_model_signature"
    )