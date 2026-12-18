from sklearn.metrics import classification_report, roc_auc_score, average_precision_score

def evaluate(y, y_pred, y_prob=None):
    if y is None or y_pred is None:
        raise ValueError("y and y_pred are required.")
    if len(y) != len(y_pred):
        raise ValueError("y and y_pred must contain the same number of values.")
    if y_prob is not None and len(y) != len(y_prob):
        raise ValueError("y_prob must contain the same number of values as y.")

    print(classification_report(y, y_pred))

    if y_prob is not None:
        print("ROC-AUC: ", roc_auc_score(y, y_prob))
        print("PR-AUC: ", average_precision_score(y, y_prob))