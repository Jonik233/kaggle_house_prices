# import pytest
# import numpy as np
# from pathlib import Path
# from include.src.train import train
# from unittest.mock import patch, MagicMock
# 
#
# @pytest.fixture
# def dummy_env_config():
#     return {
#         "MODEL_DUMP_PATH": "dummy_model.pkl",
#         "ML_TRACKING_URI": "http://dummy-mlflow:5000"
#     }
#
#
# @pytest.fixture
# def dummy_data():
#     return np.array([[1, 2], [3, 4]]), np.array([0, 1])
#
#
# @pytest.fixture
# def mock_model():
#     model = MagicMock()
#     model.__class__.__name__ = "DummyModel"
#     return model
#
#
# @patch("your_module.os.remove")
# @patch("your_module.Path.exists", return_value=True)
# @patch("your_module.joblib.dump")
# @patch("your_module.get_scores")
# def test_train_standard_execution(mock_get_scores, mock_dump, mock_exists, mock_remove,
#                                   mock_model, dummy_env_config, dummy_data):
#     """Test the baseline execution path without plotting or MLflow."""
#     train_inputs, train_labels = dummy_data
#
#     # Setup mock returns
#     mock_get_scores.return_value = ({"acc": 0.9}, {"acc": 0.8})
#
#     # Execute
#     train(mock_model, dummy_env_config, train_inputs, train_labels)
#
#     # Assertions
#     mock_get_scores.assert_called_once_with(mock_model, train_inputs, train_labels)
#     mock_model.fit.assert_called_once_with(train_inputs, train_labels)
#
#     # Check file operations
#     mock_exists.assert_called_once()
#     mock_remove.assert_called_once_with(Path(dummy_env_config["MODEL_DUMP_PATH"]))
#     mock_dump.assert_called_once_with(mock_model, dummy_env_config["MODEL_DUMP_PATH"])
#
#
# @patch("your_module.run_mlflow_tracking")
# @patch("your_module.plot_learning_curves")
# @patch("your_module.joblib.dump")
# @patch("your_module.get_scores", return_value=({"acc": 0.9}, {"acc": 0.8}))
# @patch("your_module.Path.exists", return_value=False)
# def test_train_with_plot_and_mlflow(mock_exists, mock_get_scores, mock_dump, mock_plot,
#                                     mock_mlflow, mock_model, dummy_env_config, dummy_data):
#     """Test that MLflow and plotting are triggered when flags are True."""
#     train_inputs, train_labels = dummy_data
#
#     # Execute
#     train(mock_model, dummy_env_config, train_inputs, train_labels, plot=True, mlflow_tracking=True)
#
#     # Assert plot was called with save_plot=True
#     mock_plot.assert_called_once_with(mock_model, train_inputs, train_labels, 5, True)
#
#     # Assert MLflow was triggered with correct tags and metrics
#     mock_mlflow.assert_called_once()
#     mlflow_kwargs = mock_mlflow.call_args.kwargs
#     assert mlflow_kwargs["model_name"] == "DummyModel"
#     assert mlflow_kwargs["tracking_uri"] == dummy_env_config["ML_TRACKING_URI"]
#     assert mlflow_kwargs["train_metrics"] == {"acc": 0.9}