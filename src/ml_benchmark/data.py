import pandas as pd
from pathlib import Path

DATA_DIR = Path("../data").resolve()
TRAIN_PATH = DATA_DIR / "adult_train.csv"
TEST_PATH = DATA_DIR / "adult_test.csv"

def load_adult_census_data():
    try:
        df_train = pd.read_csv(TRAIN_PATH)
        df_test = pd.read_csv(TEST_PATH)
    except Exception as e:
        raise(f"Error loading dataset: {e}")
    
    X_train = df_train.drop(columns=["Target"])
    X_test = df_test.drop(columns=["Target"])
    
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