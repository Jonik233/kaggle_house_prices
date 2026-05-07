####### Dataset Version: V3 #######


# Path to env file with dir keys
ENV_FILE_PATH = ".env"


##### Data types section #####
CONVERT_TYPES = {
    "MSSubClass": "object",
    "OverallQual": "object",
    "OverallCond": "object"
}


##### Feature section #####

# Label of a target variable
TARGET = "SalePrice"

# Skewed columns that need to be log-scaled
LOG_SCALE_COLUMNS = [

    # General house features
    "1stFlrSF", "GrLivArea", "HouseAge",

    # House exterior features
    "MasVnrArea", "WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch",

    # House site features
    "LotFrontage", "LotArea", "PoolArea",

    # House garage features
    "GarageAge", "GarageArea",

    # House basement features
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",

    # House sale features
    "MiscVal"
]

# Columns that need to be scaled
STANDARD_SCALE_COLUMNS = [

    # General house features
    "YearBuilt", "YearRemodAdd", "LowQualFinSF", "2ndFlrSF", "1stFlrSF", "GrLivArea",

    # Houseroom features
    "FullBath", "HalfBath", "BedroomAbvGr", "KitchenAbvGr", "TotRmsAbvGrd",

    # House exterior features
    "MasVnrArea", "WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch",

    # House site features
    "LotFrontage", "LotArea", "PoolArea",

    # House site and utilities features
    "Fireplaces",

    # House garage features
    "GarageYrBlt", "GarageAge", "GarageCars", "GarageArea",

    # House basement features
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",

    # House sale features
    "MiscVal", "MoSold", "YrSold"
]

# Columns to drop
COLUMNS_TO_DROP = ["Id", TARGET]

# Numerical columns that need to be filled by na imputer
NUMERICAL_COLUMNS_TO_FILL = ["MasVnrArea", "LotFrontage"]

# Categorical columns that need to be filled by na imputer
CATEGORICAL_COLUMNS_TO_FILL = ["Electrical"]

# Columns that will be filled and their corresponding values
COLUMNS_TO_BIN = {
    "Neighborhood": {
        "Ex": ["NoRidge", "NridgHt", "StoneBr"],
        "Gr": ["Crawfor", "ClearCr", "Somerst", "Veenker", "Timber"],
        "Gd": ["SawyerW", "NWAmes", "Gilbert", "Blmngtn", "CollgCr"],
        "Me": ["Sawyer", "Blueste", "SWISU", "NPkVill", "NAmes", "Mitchel"],
        "Po": ["MeadowV", "IDOTRR", "BrDale", "BrkSide", "Edwards", "OldTown"]
    }
}

######## Feature selection parameters section ########

# Variance threshold
VAR_THRESHOLD = 0.001