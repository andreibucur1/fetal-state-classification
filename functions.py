import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
from sklearn.metrics import confusion_matrix, accuracy_score, cohen_kappa_score


def f_test_predictors(X, y):
    n = len(X)#n.o observations

    sizes = y.value_counts().sort_index()#index = classes
    q = len(sizes)#n.o classes
    means = X.groupby(y).mean()
    overall = X.mean()

    ssb = ((means - overall) ** 2).mul(sizes, axis=0).sum()

    sst = ((X - overall) ** 2).sum()

    ssw = sst - ssb

    F = (ssb / (q - 1)) / (ssw / (n - q))
    p = f_dist.sf(F, q - 1, n - q)
    return pd.DataFrame({"F": F, "p-value": p}).sort_values("F", ascending=False)

def evaluate(model, X, y, name, split):
    pred = model.predict(X)

    table = pd.DataFrame(
        {"true": y, "predicted": pred},
        index=X.index,
    )

    table["correct"] = table["true"] == table["predicted"]

    cm = pd.DataFrame(confusion_matrix(y, pred),
                      index=model.classes_, columns=model.classes_)

    acc = accuracy_score(y, pred)
    kappa = cohen_kappa_score(y, pred)

    recall = pd.Series(np.diag(cm), index=cm.index) / cm.sum(axis=1)

    table.to_csv(f"data_out/{name}_{split}_predictions.csv", index_label="Id")
    cm.to_csv(f"data_out/{name}_{split}_confusion.csv")
    return cm, acc, kappa, recall

