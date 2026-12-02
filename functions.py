import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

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




