import numpy as np
import pytest
from unittest.mock import patch, Mock
from include.src.train import train


@pytest.fixture
def mock_data():
    train_inputs = np.array([[10, 20], [30, 40]])
    train_labels = np.array([1, 0])
    return train_inputs, train_labels


@pytest.fixture
def mock_metrics():
    train_metrics = {"Train RMSE": 0.97, "Train Loss": 0.15}
    val_metrics = {"Val RMSE": 0.85, "Val Loss": 0.35}
    return train_metrics, val_metrics


@patch("include.src.train.get_scores")
def test_train_standard_execution(mock_get_scores, mock_data, mock_metrics):
    """Tests the primary execution path without plotting."""

    train_inputs, train_labels = mock_data
    mock_train_metrics, mock_val_metrics = mock_metrics

    # Configure the mocked function to return our dictionary metrics
    mock_get_scores.return_value = (mock_train_metrics, mock_val_metrics)

    mock_model = Mock()

    # Execute
    train_res, val_res = train(
        model=mock_model,
        train_inputs=train_inputs,
        train_labels=train_labels,
        plot=False
    )

    # Assert dependencies were called correctly
    mock_get_scores.assert_called_once_with(mock_model, train_inputs, train_labels)
    mock_model.fit.assert_called_once_with(train_inputs, train_labels)

    # Assert outputs match exactly
    assert train_res == mock_train_metrics
    assert val_res == mock_val_metrics


@patch("include.src.train.plot_learning_curves")
@patch("include.src.train.get_scores")
def test_train_with_plotting(mock_get_scores, mock_plot, mock_data, mock_metrics):
    """Tests that the plotting branch successfully triggers the plotting utility."""

    train_inputs, train_labels = mock_data
    mock_get_scores.return_value = mock_metrics
    mock_model = Mock()

    # Execute with plotting enabled
    train(
        model=mock_model,
        train_inputs=train_inputs,
        train_labels=train_labels,
        plot=True,
        save_plot=True
    )

    # Verify the plotting utility was called with the correct parameters
    mock_plot.assert_called_once_with(mock_model, train_inputs, train_labels, 5, True)