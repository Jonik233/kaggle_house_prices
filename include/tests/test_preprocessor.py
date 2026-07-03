import pytest
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from include.src.preprocessing import DataPreprocessor
from include.src.config import (
    COLUMNS_TO_DROP,
    CONVERT_TO_DTYPES
)


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def dummy_data() -> pd.DataFrame:
    """
    Creates a minimal, synthetic DataFrame for testing.
    NOTE: You must adjust these columns to match exactly what your
    config.py (TARGET, COLUMNS_TO_DROP, etc.) expects to see.
    """
    return pd.DataFrame(data = {
                                'Id': [1, 2],
                                'MSSubClass': [60, 20],
                                'MSZoning': ['RL', 'RL'],
                                'LotFrontage': [65.0, 80.0],
                                'LotArea': [8450, 9600],
                                'Street': ['Pave', 'Pave'],
                                'Alley': [np.nan, np.nan],
                                'LotShape': ['Reg', 'Reg'],
                                'LandContour': ['Lvl', 'Lvl'],
                                'Utilities': ['AllPub', 'AllPub'],
                                'LotConfig': ['Inside', 'FR2'],
                                'LandSlope': ['Gtl', 'Gtl'],
                                'Neighborhood': ['CollgCr', 'Veenker'],
                                'Condition1': ['Norm', 'Feedr'],
                                'Condition2': ['Norm', 'Norm'],
                                'BldgType': ['1Fam', '1Fam'],
                                'HouseStyle': ['2Story', '1Story'],
                                'OverallQual': [7, 6],
                                'OverallCond': [5, 8],
                                'YearBuilt': [2003, 1976],
                                'YearRemodAdd': [2003, 1976],
                                'RoofStyle': ['Gable', 'Gable'],
                                'RoofMatl': ['CompShg', 'CompShg'],
                                'Exterior1st': ['VinylSd', 'MetalSd'],
                                'Exterior2nd': ['VinylSd', 'MetalSd'],
                                'MasVnrType': ['BrkFace', np.nan],
                                'MasVnrArea': [196.0, 0.0],
                                'ExterQual': ['Gd', 'TA'],
                                'ExterCond': ['TA', 'TA'],
                                'Foundation': ['PConc', 'CBlock'],
                                'BsmtQual': ['Gd', 'Gd'],
                                'BsmtCond': ['TA', 'TA'],
                                'BsmtExposure': ['No', 'Gd'],
                                'BsmtFinType1': ['GLQ', 'ALQ'],
                                'BsmtFinSF1': [706, 978],
                                'BsmtFinType2': ['Unf', 'Unf'],
                                'BsmtFinSF2': [0, 0],
                                'BsmtUnfSF': [150, 284],
                                'TotalBsmtSF': [856, 1262],
                                'Heating': ['GasA', 'GasA'],
                                'HeatingQC': ['Ex', 'Ex'],
                                'CentralAir': ['Y', 'Y'],
                                'Electrical': ['SBrkr', 'SBrkr'],
                                '1stFlrSF': [856, 1262],
                                '2ndFlrSF': [854, 0],
                                'LowQualFinSF': [0, 0],
                                'GrLivArea': [1710, 1262],
                                'BsmtFullBath': [1, 0],
                                'BsmtHalfBath': [0, 1],
                                'FullBath': [2, 2],
                                'HalfBath': [1, 0],
                                'BedroomAbvGr': [3, 3],
                                'KitchenAbvGr': [1, 1],
                                'KitchenQual': ['Gd', 'TA'],
                                'TotRmsAbvGrd': [8, 6],
                                'Functional': ['Typ', 'Typ'],
                                'Fireplaces': [0, 1],
                                'FireplaceQu': [np.nan, 'TA'],
                                'GarageType': ['Attchd', 'Attchd'],
                                'GarageYrBlt': [np.nan, 1976.0],
                                'GarageFinish': ['RFn', 'RFn'],
                                'GarageCars': [2, 2],
                                'GarageArea': [548, 460],
                                'GarageQual': ['TA', 'TA'],
                                'GarageCond': ['TA', 'TA'],
                                'PavedDrive': ['Y', 'Y'],
                                'WoodDeckSF': [0, 298],
                                'OpenPorchSF': [61, 0],
                                'EnclosedPorch': [0, 0],
                                '3SsnPorch': [0, 0],
                                'ScreenPorch': [0, 0],
                                'PoolArea': [0, 0],
                                'PoolQC': [np.nan, np.nan],
                                'Fence': [np.nan, np.nan],
                                'MiscFeature': [np.nan, np.nan],
                                'MiscVal': [0, 0],
                                'MoSold': [2, 5],
                                'YrSold': [2008, 2007],
                                'SaleType': ['WD', 'WD'],
                                'SaleCondition': ['Normal', 'Normal'],
                                'SalePrice': [208500, 181500]
    }).astype({"Alley": "object", "FireplaceQu": "object", "PoolQC": "object", "Fence": "object", "MiscFeature": "object"})


@pytest.fixture
def preprocessor() -> DataPreprocessor:
    """Returns a raw, unfitted preprocessor."""
    return DataPreprocessor(verbose=False)


@pytest.fixture
def fitted_preprocessor(dummy_data) -> DataPreprocessor:
    """Returns a preprocessor fitted on the synthetic dummy data."""
    prep = DataPreprocessor(verbose=False)
    prep.fit(dummy_data)
    return prep


# ==========================================
# TESTS: INIT & EXCEPTIONS
# ==========================================

def test_preprocessor_init(preprocessor):
    """Test that properties are correctly initialized."""
    assert preprocessor.verbose is False
    assert preprocessor.is_fitted is False

    # Check that inner sklearn estimators are NOT fitted yet
    with pytest.raises(NotFittedError):
        check_is_fitted(preprocessor.num_imputer)


def test_transform_unfitted_raises_error(preprocessor, dummy_data):
    """Ensure transform fails explicitly if called before fit."""
    with pytest.raises(ValueError, match="Preprocessor not fitted!"):
        preprocessor.transform(dummy_data)


# ==========================================
# TESTS: FITTING & I/O
# ==========================================

def test_preprocessor_fit(preprocessor, dummy_data):
    """Test the fit pipeline successfully marks as fitted and trains estimators."""
    preprocessor.fit(dummy_data)

    assert preprocessor.is_fitted is True
    # Sklearn's check_is_fitted returns None if fitted, raises error otherwise
    assert check_is_fitted(preprocessor.num_imputer) is None
    assert check_is_fitted(preprocessor.cat_imputer) is None
    assert check_is_fitted(preprocessor.encoder) is None
    assert check_is_fitted(preprocessor.scaler) is None
    assert check_is_fitted(preprocessor.selector_pipe) is None


# ==========================================
# TESTS: INDIVIDUAL TRANSFORMATIONS
# ==========================================

def test_fill_na(fitted_preprocessor, dummy_data):
    """Test imputation logic and custom NA filling logic."""
    df_raw = dummy_data.copy()
    df_filled = fitted_preprocessor.fill_na(df_raw)

    # Assert redundant columns are dropped
    assert not any(col in df_filled.columns for col in COLUMNS_TO_DROP)

    # Assert standard missing values are filled
    assert df_filled[fitted_preprocessor.numerical_columns_to_fill].isna().sum().sum() == 0
    assert df_filled[fitted_preprocessor.categorical_columns_to_fill].isna().sum().sum() == 0

    # Assert custom GarageYrBlt logic applied
    # In dummy_data, index 0 had np.nan for GarageYrBlt but 2003 for YearBuilt
    assert df_filled.loc[0, "GarageYrBlt"] == 2003


def test_add_custom_columns(preprocessor, dummy_data):
    """Test feature engineering logic."""
    df_engineered = preprocessor.add_custom_columns(dummy_data.copy())

    assert "GarageAge" in df_engineered.columns
    assert "HouseAge" in df_engineered.columns

    # Test that clipping works (age should never be negative)
    assert (df_engineered["GarageAge"].dropna() >= 0).all()
    assert (df_engineered["HouseAge"].dropna() >= 0).all()


def test_convert_to_types(preprocessor, dummy_data):
    """Test type conversion configuration."""
    df = preprocessor.convert_cat_to_new_tps(dummy_data.copy())
    for col, expected_type in CONVERT_TO_DTYPES.items():
        assert df[col].dtype == expected_type


# ==========================================
# TESTS: END-TO-END TRANSFORM
# ==========================================

def test_transform_without_split(fitted_preprocessor, dummy_data):
    """Test the complete transform pipeline returning just inputs."""
    result = fitted_preprocessor.transform(dummy_data, split=False)

    assert isinstance(result, np.ndarray)
    # Ensure it's 2D array
    assert len(result.shape) == 2


def test_transform_with_split(fitted_preprocessor, dummy_data):
    """Test the complete transform pipeline returning inputs and labels."""
    inputs, labels = fitted_preprocessor.transform(dummy_data, split=True)

    assert isinstance(inputs, np.ndarray)
    assert isinstance(labels, np.ndarray)

    # Inputs and labels should have the same number of rows
    assert inputs.shape[0] == labels.shape[0]

    # Labels should be 1D
    assert len(labels.shape) == 1

    # Target in dummy data was e.g. 150000, labels should be log1p scaled
    assert np.isclose(labels[0], np.log1p(208500))