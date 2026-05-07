import joblib
import numpy as np
import pandas as pd
from typing import Union, Tuple

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_selection import VarianceThreshold

from config import (
    TARGET,
    LOG_SCALE_COLUMNS,
    STANDARD_SCALE_COLUMNS,
    COLUMNS_TO_DROP,
    NUMERICAL_COLUMNS_TO_FILL,
    CATEGORICAL_COLUMNS_TO_FILL,
    COLUMNS_TO_BIN,
    CONVERT_TYPES,
    VAR_THRESHOLD
)

np.random.seed(42)


################### PreprocessingVersion: V3 ###################


class DataPreprocessor:

    def __init__(self, save_path:str):
        self.save_path = save_path

        # Initializing preprocessors
        self.num_imputer = SimpleImputer(strategy="mean")
        self.cat_imputer = SimpleImputer(strategy="most_frequent")
        self.encoder = DictVectorizer(separator="_")
        self.scaler = StandardScaler()
        self.selector_pipe = Pipeline([
            ( "variance_thr", VarianceThreshold(threshold=VAR_THRESHOLD) )
        ]).set_output(transform="pandas")

        # Initializing flag for marking fitting step
        self.is_fitted = False


    def fill_na(self, df: pd.DataFrame) -> pd.DataFrame:

        # Converting columns specified in CONVERT_TYPES to needed data types
        for cat, tp in CONVERT_TYPES.items():
            df[cat] = df[cat].astype(tp)

        if not self.is_fitted:
            self.num_imputer.fit(df[NUMERICAL_COLUMNS_TO_FILL])
            self.cat_imputer.fit(df[CATEGORICAL_COLUMNS_TO_FILL])

        # Applying imputers
        df[NUMERICAL_COLUMNS_TO_FILL] = self.num_imputer.transform(df[NUMERICAL_COLUMNS_TO_FILL])
        df[CATEGORICAL_COLUMNS_TO_FILL] = self.cat_imputer.transform(df[CATEGORICAL_COLUMNS_TO_FILL])

        # All other categorical features fill with NA category
        categorical_columns = df.dtypes=="object"
        df.loc[:, categorical_columns] = df.loc[:, categorical_columns].fillna("NA")

        # Custom na filling for GarageYrBlt feature
        no_garage_indxs = df.GarageYrBlt.isna()
        df.loc[no_garage_indxs, "GarageYrBlt"] = df.loc[no_garage_indxs, "YearBuilt"]

        return df


    def encode(self, df: pd.DataFrame) -> pd.DataFrame:

        # Converting DataFrame into dict object
        df_dict = df.to_dict(orient="records")

        if not self.is_fitted:
            self.encoder.fit(df.to_dict(orient="records"))

        # Applying encoder
        df_sparse = self.encoder.transform(df_dict)

        # Recreating data frame
        df_columns = self.encoder.get_feature_names_out()
        df = pd.DataFrame(
            data=df_sparse.toarray(),
            columns=df_columns,
            index=df.index
        )

        return df


    def scale(self, df: pd.DataFrame) -> pd.DataFrame:

        # Applying log-scaling
        df[LOG_SCALE_COLUMNS] = np.log1p(df[LOG_SCALE_COLUMNS])

        if not self.is_fitted:
            self.scaler.fit(df[STANDARD_SCALE_COLUMNS])

        # Applying standard scaling
        df[STANDARD_SCALE_COLUMNS] = self.scaler.transform(df[STANDARD_SCALE_COLUMNS])
        return df


    def select_features(self, df:pd.DataFrame, verbose:bool=True) -> pd.DataFrame:
        """
        Drops redundant columns and conducts feature selection using a Pipeline.
        :param verbose: if set to True logs percentage of selected features
        :param df: input pandas.DataFrame
        :return: pandas.DataFrame
        """

        # Dropping redundant columns
        df = df.drop(columns=COLUMNS_TO_DROP, errors="ignore")

        if not self.is_fitted:
            self.selector_pipe.fit(df)

        # Applying selectors
        num_initial = df.shape[1]
        df = self.selector_pipe.transform(df)

        # Logging
        if verbose:
            pipeline_items = self.selector_pipe.named_steps.items()

            print("\n" + "-"*50 + "\nSelecting features...\n" + "-"*50)

            for i, (name, step) in enumerate(pipeline_items, start=1):
                num_current = len(step.get_feature_names_out())
                pct = (num_current / num_initial) * 100
                print(f"{i}. Applied: {step.__class__.__name__}({step.get_params()}): "
                      f"kept {pct:.2f}% of features ({num_current}/{num_initial})")

                num_initial = num_current

        return df


    def bin_columns(self, df: pd.DataFrame) -> pd.DataFrame:

        # Binning
        for column in COLUMNS_TO_BIN:
            mappings = {
                old_value: cls
                for cls, old_values in COLUMNS_TO_BIN[column].items()
                for old_value in old_values
            }
            df[column] = df[column].replace(mappings)

        return df


    def preprocess_data(self, df: pd.DataFrame,
                        split: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Applies a pipeline of transformations to a given pandas.DataFrame
        :param df: input pandas.DataFrame
        :param split: bool value, if True - splits on inputs and labels
        :return: np.ndarray
        """

        labels = None

        if split:
            labels = df[[TARGET]].values.ravel().astype(np.float32)
            labels = np.log1p(labels)

        # Filling nan values using numerical and categorical imputers
        df = self.fill_na(df)

        # Binning columns
        df = self.bin_columns(df)

        # Applying binary encoding and OneHotEncoder(to columns with diverse categories)
        df = self.encode(df)

        # Feature selection
        df = self.select_features(df)

        # Applying StandardScaler
        df = self.scale(df)

        if not self.is_fitted:
            self.is_fitted = True
            self._save()

        inputs = df.values.astype(np.float32)

        if split:
            return inputs, labels
        else:
            return inputs


    def _save(self) -> None:
        joblib.dump(self, self.save_path)


    @classmethod
    def load(cls, path: str):
        return joblib.load(path)