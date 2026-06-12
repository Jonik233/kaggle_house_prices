import numpy as np
from typing import Tuple

from include.src.scores import get_scores
from include.src.plotting_utils import plot_learning_curves

np.random.seed(42)


def train(model,
          train_inputs:np.ndarray,
          train_labels:np.ndarray,
          plot=False,
          save_plot=False) -> Tuple:
    """
    Trains a specified model on the titanic dataset
    """

    # Fetching metrics using cross validation
    train_metrics, val_metrics = get_scores(model, train_inputs, train_labels)

    print("Training" + "\n" + "-" * 30)
    for key, value in train_metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nValidation" + "\n" + "-" * 30)
    for key, value in val_metrics.items():
        print(f"{key}: {value:.4f}")

    # Plotting and saving metrics if plot is True
    if plot:
        plot_learning_curves(model, train_inputs, train_labels, 5, save_plot)

    # Training model and loading it into the dump
    model.fit(train_inputs, train_labels)

    return train_metrics, val_metrics