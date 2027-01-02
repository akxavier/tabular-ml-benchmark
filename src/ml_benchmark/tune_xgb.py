# XGBoost Tuning with Optuna

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from ml_benchmark.preprocessing import column_transformer
from ml_benchmark.data import load_adult_census_data

SEED = 42

X_train, _, y_train, _ = load_adult_census_data()

# 5-fold stratified cross val
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

def objective(trial):
    params = {
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.2, log=True
        ),
        "n_estimators": trial.suggest_int(
            "n_estimators", 200, 1000
        ),
        "max_depth": trial.suggest_int(
            "max_depth", 2, 8
        ),
        "min_child_weight": trial.suggest_int(
            "min_child_weight", 1, 10
        ),
        "subsample": trial.suggest_float(
            "subsample", 0.6, 1.0
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.6, 1.0
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", 1e-3, 10
        )
    }
    
    num_cols = X_train.select_dtypes(include="number").columns
    cat_cols = X_train.select_dtypes(include=["str", "object"]).columns
    
    preprocessor = column_transformer(
        num_cols,
        cat_cols,
        scale=False
    )
    
    xgb = XGBClassifier(
        **params,
        eval_metric="logloss",
        device="cuda",
        tree_method="hist",
        n_jobs=1,
        random_state=SEED
    )
    
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("xgb", xgb)
    ])
    
    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring='average_precision',
        n_jobs=1
    )
    
    mean_score = scores["test_score"].mean()
    std_score = scores["test_score"].std()
    
    trial.set_user_attr("std_score", float(std_score))
    
    return mean_score
