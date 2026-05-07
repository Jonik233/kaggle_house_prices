import optuna
import numpy as np
import pandas as pd

from include.src.preprocessing import DataPreprocessor

from sklearn.model_selection import KFold
from sklearn.metrics import root_mean_squared_error
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet

np.random.seed(42)


def ml_objective(trial, df: pd.DataFrame):

    model_param_grid = {
        "alpha": trial.suggest_float("alpha", 0.1, 3, step=0.1),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.1, 1, step=0.1)
    }

    selector_param_grid = {
        "var_threshold": trial.suggest_float("var_threshold", 1e-3, 1, log=True)
    }

    preprocessor = DataPreprocessor(**selector_param_grid, verbose=False)
    preprocessor.fit(df)
    trial_inputs, trial_labels = preprocessor.transform(df=df, split=True)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_predicts = np.empty(5)

    for idx, (train_idx, test_idx) in enumerate(cv.split(trial_inputs, trial_labels)):
        train_inputs, test_inputs = trial_inputs[train_idx], trial_inputs[test_idx]
        train_labels, test_labels = trial_labels[train_idx], trial_labels[test_idx]

        model = ElasticNet(**model_param_grid, random_state=42)

        model.fit(train_inputs, train_labels)
        preds = model.predict(test_inputs)
        score = root_mean_squared_error(test_labels, preds)
        cv_predicts[idx] = score

        trial.report(score, idx)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return np.mean(cv_predicts)