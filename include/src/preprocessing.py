import os
import mlflow
import joblib
import numpy as np
import pandas as pd
from typing import Union, Tuple, List
from mlflow.exceptions import MlflowException

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_selection import VarianceThreshold

from include.src.config import (
    TARGET,
    LOG_SCALE_COLUMNS,
    STANDARD_SCALE_COLUMNS,
    COLUMNS_TO_DROP,
    COLUMNS_TO_BIN,
    CONVERT_TO_DTYPES
)

np.random.seed(42)


################### PreprocessingVersion: V4 ###################


class DataPreprocessor:

    def __init__(self, var_threshold:float=0.01, verbose:bool=True):
        self.verbose = verbose

        # Initializing preprocessors
        self.num_imputer = SimpleImputer(strategy="mean")
        self.cat_imputer = SimpleImputer(strategy="constant", fill_value="NA")
        self.encoder = DictVectorizer(separator="_")
        self.scaler = StandardScaler()
        self.selector_pipe = Pipeline([
            ( "variance_thr", VarianceThreshold(threshold=var_threshold) )
        ]).set_output(transform="pandas")

        # Initializing flag for marking fitting step
        self.is_fitted = False

        # Initializing feature config
        self.log_scale_columns = LOG_SCALE_COLUMNS.copy()
        self.standard_scale_columns = STANDARD_SCALE_COLUMNS.copy()
        self.numerical_columns_to_fill = None
        self.categorical_columns_to_fill = None
        self.columns_to_bin = COLUMNS_TO_BIN.copy()
        self.convert_to_dtypes = CONVERT_TO_DTYPES.copy()


    def fit(self, df:pd.DataFrame) -> object:
        self._run_fit_pipeline(df)
        self.is_fitted = True
        return self


    def _filter_out_columns(self, df_columns: List[str]) -> None:
        available_cols = set(df_columns)
        self.log_scale_columns = [c for c in self.log_scale_columns if c in available_cols]
        self.standard_scale_columns = [c for c in self.standard_scale_columns if c in available_cols]


    def _run_fit_pipeline(self, df:pd.DataFrame) -> object:

        # Creating a copy to preserve original data frame in case transform method will be invoked on this same data
        df_work = df.copy()

        # Dropping redundant columns
        df_work = df_work.drop(columns=COLUMNS_TO_DROP, errors="ignore")

        ### Recreating type conversion ###
        df_work = self.convert_cat_to_new_tps(df_work)

        ### Fitting imputers and imitating further transformations from fill_na method ###
        self.numerical_columns_to_fill = df_work.select_dtypes(include=[np.number]).columns.tolist()

        self.numerical_columns_to_fill.remove(TARGET)
        self.numerical_columns_to_fill.remove("GarageYrBlt")

        df_work[self.numerical_columns_to_fill] = self.num_imputer.fit_transform(df_work[self.numerical_columns_to_fill])

        self.categorical_columns_to_fill = df_work.select_dtypes(include=["object"]).columns.tolist()
        df_work[self.categorical_columns_to_fill] = self.cat_imputer.fit_transform(df_work[self.categorical_columns_to_fill])

        no_garage_indxs = df_work.GarageYrBlt.isna()
        df_work.loc[no_garage_indxs, "GarageYrBlt"] = df_work.loc[no_garage_indxs, "YearBuilt"]

        # Creating additional columns, rich in information
        df_work["GarageAge"] = (df_work["YrSold"] - df_work["GarageYrBlt"]).clip(lower=0)
        df_work["HouseAge"] = (df_work["YrSold"] - df_work["YearBuilt"]).clip(lower=0)

        ### Recreating column binning ###
        df_work = self.bin_columns(df_work)

        ### Fitting encoder and applying further transformations from encode method ###
        df_dict = df_work.to_dict(orient="records")

        # Applying encoder
        df_sparse = self.encoder.fit_transform(df_dict)

        # Recreating data frame
        df_columns = self.encoder.get_feature_names_out()
        df_work = pd.DataFrame(
            data=df_sparse.toarray(),
            columns=df_columns,
            index=df_work.index
        )

        ### Fitting selector pipeline and applying further transformations from select_features method ###
        # Dropping redundant columns
        df_work = df_work.drop(columns=COLUMNS_TO_DROP, errors="ignore")

        # Fitting feature selectors
        df_work = self.selector_pipe.fit_transform(df_work)

        # Filtering out unselected features from config
        self._filter_out_columns(df_columns=df_work.columns.tolist())

        ### Fitting scaler and applying further transformations from scale method ###
        # Applying log-scaling
        df_work[self.log_scale_columns] = np.log1p(df_work[self.log_scale_columns])

        # Applying standard scaling
        df_work[self.standard_scale_columns] = self.scaler.fit_transform(df_work[self.standard_scale_columns])

        return self


    def transform(self, df:pd.DataFrame, split:bool=False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        if not self.is_fitted:
            raise ValueError("Preprocessor not fitted!")
        return self._run_transformer_pipeline(df.copy(), split=split)


    def fill_na(self, df:pd.DataFrame) -> pd.DataFrame:

        # Dropping redundant columns
        df = df.drop(columns=COLUMNS_TO_DROP, errors="ignore")

        # Applying imputers
        df[self.numerical_columns_to_fill] = self.num_imputer.transform(df[self.numerical_columns_to_fill])
        df[self.categorical_columns_to_fill] = self.cat_imputer.transform(df[self.categorical_columns_to_fill])

        # Custom na filling for GarageYrBlt feature
        no_garage_indxs = df.GarageYrBlt.isna()
        df.loc[no_garage_indxs, "GarageYrBlt"] = df.loc[no_garage_indxs, "YearBuilt"]

        return df


    def add_custom_columns(self, df:pd.DataFrame) -> pd.DataFrame:
        df["GarageAge"] = (df["YrSold"] - df["GarageYrBlt"]).clip(lower=0)
        df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
        return df


    def convert_cat_to_new_tps(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(self.convert_to_dtypes) != 0:
            for cat, tp in self.convert_to_dtypes.items():
                df[cat] = df[cat].astype(tp)

        return df


    def encode(self, df: pd.DataFrame) -> pd.DataFrame:

        # Converting DataFrame into dict object
        df_dict = df.to_dict(orient="records")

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
        if len(self.log_scale_columns) != 0:
            df[self.log_scale_columns] = np.log1p(df[self.log_scale_columns])

        # Applying standard scaling
        if len(self.standard_scale_columns) != 0:
            df[self.standard_scale_columns] = self.scaler.transform(df[self.standard_scale_columns])

        return df


    def select_features(self, df:pd.DataFrame) -> pd.DataFrame:

        # Applying selectors
        num_initial = df.shape[1]
        df = self.selector_pipe.transform(df)

        # Logging
        if self.verbose:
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
        if len(self.columns_to_bin) != 0:
            for column in self.columns_to_bin:
                mappings = {
                    old_value: cls
                    for cls, old_values in self.columns_to_bin[column].items()
                    for old_value in old_values
                }
                df[column] = df[column].replace(mappings)

        return df


    def _run_transformer_pipeline(self, df: pd.DataFrame,
                                        split: bool = False
                                  ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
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
            df = df.drop(columns=[TARGET])

        # Converting columns specified in CONVERT_TYPES to needed data types
        df = self.convert_cat_to_new_tps(df)

        # Filling nan values using numerical and categorical imputers
        df = self.fill_na(df)

        # Creating additional columns, rich in information
        df = self.add_custom_columns(df)

        # Binning columns
        df = self.bin_columns(df)

        # Applying binary encoding and OneHotEncoder(to columns with diverse categories)
        df = self.encode(df)

        # Feature selection
        df = self.select_features(df)

        # Applying StandardScaler
        df = self.scale(df)

        inputs = df.values.astype(np.float32)

        if split:
            return inputs, labels
        else:
            return inputs


    @classmethod
    def load(cls):
        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        preprocessor_path = os.environ["PREPROCESSOR_ARTIFACT_PATH"]
        run_id = os.environ["RUN_ID"]

        artifacts = mlflow.artifacts.list_artifacts(run_id=run_id)
        artifact_paths = {artifact.path for artifact in artifacts}

        if preprocessor_path not in artifact_paths:
            raise MlflowException

        local_tmp_path = mlflow.artifacts.download_artifacts(
            run_id=run_id,
            artifact_path=preprocessor_path
        )
        preprocessor = joblib.load(local_tmp_path)
        return preprocessor