import pandas as pd
from pathlib import Path

DATA_DIR = Path("../data").resolve()
TRAIN_PATH = DATA_DIR / "adult_train.csv"
TEST_PATH = DATA_DIR / "adult_test.csv"

def load_adult_census_data():
    try:
        df_train = pd.read_csv(TRAIN_PATH)
        df_test = pd.read_csv(TEST_PATH, skiprows=[1])
    except Exception as e:
        raise RuntimeError(f"Error loading dataset: {e}")
    
    # split features and targets
    X_train = df_train.drop(columns=["Target"])
    X_test = df_test.drop(columns=["Target"])
    
    # remove leading and trailing whitespaces from categorical columns
    cat_cols = X_train.select_dtypes(include=["str", "object"]).columns
    
    X_train[cat_cols] = X_train[cat_cols].apply(
        lambda col: col.str.strip()
    )
    
    X_test[cat_cols] = X_test[cat_cols].apply(
        lambda col: col.str.strip()
    )
    
    # map target values to 0 and 1
    y_train = df_train["Target"].str.strip().map({
        "<=50K": 0,
        ">50K": 1,
    })
    
    y_test = df_test["Target"] \
        .str.strip() \
        .str.rstrip('.') \
        .map({
            "<=50K": 0,
            ">50K": 1
        })
        
    return X_train, X_test, y_train, y_test