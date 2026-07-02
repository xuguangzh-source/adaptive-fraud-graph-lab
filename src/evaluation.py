
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

def evaluate(y_true, y_pred):
    y_bin = (y_pred > 0.5).astype(int)

    return {
        "AUC": roc_auc_score(y_true, y_pred),
        "F1": f1_score(y_true, y_bin),
        "Precision": precision_score(y_true, y_bin),
        "Recall": recall_score(y_true, y_bin)
    }
