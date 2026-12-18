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

def cross_validation_score(model, X_train, y_train):
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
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
    print(df.filter(like="test_").agg(["mean", "std"]).T)
    
    return scores