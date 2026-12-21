from sklearn.model_selection import StratifiedKFold, cross_validate
import pandas as pd

SEED = 42
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}

def cross_validation_score(model, X_train, y_train, random_state=SEED):
    if model is None:
        raise ValueError("model is required.")
    if X_train is None or y_train is None:
        raise ValueError("X_train and y_train are required.")
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must contain the same number of rows.")
    
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state
    )
    
    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        return_train_score=True,
        n_jobs=-1
    )
    
    # print cross-val scores
    df = pd.DataFrame(scores)
    print(
        df.filter(
            regex="^(train|test)_"
        ).agg(["mean", "std"]).T
    )
    
    return scores