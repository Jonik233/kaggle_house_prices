import pytest
import numpy as np
from unittest.mock import patch, Mock
from include.src.scores import get_scores


@pytest.fixture
def mock_data():
    train_inputs = np.array([[10, 20], [30, 40], [50, 60], [70, 80]])
    train_labels = np.array([1, 0, 1, 0])
    return train_inputs, train_labels


@patch('include.src.scores.cross_validate')
@patch('include.src.scores.KFold')
def test_get_scores(mock_kfold, mock_cv, mock_data):
    train_inputs, train_labels = mock_data
    mock_model = Mock()

    # Mocking KFold instance return
    mock_kfold_instance = Mock()
    mock_kfold.return_value = mock_kfold_instance

    # Mocking returned cv scores
    # Using arrays where the mean will result in exactly -0.13 and -0.10
    mock_cv.return_value = {
        "train_neg_root_mean_squared_error": np.array([-0.12, -0.14]),
        "test_neg_root_mean_squared_error": np.array([-0.08, -0.12])
    }

    # Execute
    train_metrics, val_metrics = get_scores(mock_model, train_inputs, train_labels)

    # Strict Assertions: Verify initialization parameters
    mock_kfold.assert_called_once_with(n_splits=5, shuffle=True, random_state=42)

    # Strict Assertions: Verify cross_validate was called with the mock_kfold_instance
    mock_cv.assert_called_once_with(
        mock_model,
        train_inputs,
        train_labels,
        scoring=("neg_root_mean_squared_error",),
        cv=mock_kfold_instance,
        return_train_score=True
    )

    # Assert outputs calculated the negative mean correctly
    assert train_metrics["Train RMSE"] == 0.13
    assert val_metrics["Val RMSE"] == 0.10