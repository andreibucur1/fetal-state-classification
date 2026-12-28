import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import f_classif
import numpy as np
from functions import f_test_predictors, evaluate
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import os
from sklearn.naive_bayes import GaussianNB
from charts import plot_scores, plot_distributions


f=pd.read_excel('data_in/CTG.xls', sheet_name=None)

d = f["Data"]

d.columns = d.iloc[0]

d = d.iloc[1:]
d = d.dropna(how="all")
d = d.loc[:, d.columns.notna()]
d = d[d["NSP"].notna()]

# print(d.shape)
# print(list(d.columns))
# print(d["DR"].value_counts())
# print(d.isna().sum()[d.isna().sum() > 0])
# print(d.nunique().sort_values().head(15))
#
cols = list(d.columns)
for i in range(2, 8):
    cols[i] = cols[i] + "_nr"
d.columns = cols
# print(d.columns.is_unique)

#final predictors
predictors = list(d.loc[:, "LB":"Tendency"].columns) #name of the columns
X = d[predictors].astype(float) #values
y = d["NSP"].astype(int) #target

# print(X.shape, y.shape)



#splitting the dataset in train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y) #included stratify to keep the proportions across train and test splits
# print(X_train.shape, X_test.shape)
# print(y_train.value_counts(normalize=True))
# print(y_test.value_counts(normalize=True))


train = pd.concat([X_train, y_train], axis = 1)
train.to_csv('data_in/CTG.csv', index_label="Id")
X_test.to_csv("data_in/CTG_apply.csv", index_label="Id")
y_test.to_csv("data_in/CTG_apply_real.csv", index_label="Id")

res = f_test_predictors(X_train, y_train)
# F_sk, p_sk = f_classif(X_train, y_train)
print(res.head(5))
res.to_csv("data_out/f_test_predictors.csv", index_label="Predictor")
# print(np.allclose(res.loc[X_train.columns, "F"], F_sk))


lda = LinearDiscriminantAnalysis()
lda.fit(X_train, y_train)

# print(lda.transform(X_train))

scores = pd.DataFrame(index=X_train.index, columns=["Z1", "Z2"],data=lda.transform(X_train))
# print(scores.head(5))

scores.to_csv("data_out/discriminant_scores.csv", index_label="Id")

res = f_test_predictors(scores, y_train) #discriminant power of the discriminant axes
# print(res)
res.to_csv("data_out/f_test_scores.csv", index_label="Axis")

bayes = GaussianNB()
bayes.fit(X_train, y_train)

#evaluating both models on the train set
models = {"lda": lda, "bayes": bayes}
rows = []
for name, model in models.items():
    cm, acc, kappa, recall = evaluate(model, X_train, y_train, name, "train")
    print(name, cm, acc, kappa, recall, sep="\n")
    rows.append({"model": name, "set": "train", "accuracy": acc, "kappa": kappa})

#best model is chosen by Cohen-Kappa on the train set
best = max(rows, key=lambda r: r["kappa"])["model"]
print("best model:", best)

#applying the best model on the apply set
X_apply = pd.read_csv("data_in/CTG_apply.csv", index_col="Id")
y_apply = pd.read_csv("data_in/CTG_apply_real.csv", index_col="Id")["NSP"] #real classes, used only for checking
cm, acc, kappa, recall = evaluate(models[best], X_apply, y_apply, best, "apply")
print(cm, acc, kappa, recall, sep="\n")
rows.append({"model": best, "set": "apply", "accuracy": acc, "kappa": kappa})

pd.DataFrame(rows).to_csv("data_out/model_metrics.csv", index=False)


plot_scores(scores, y_train, "data_out/lda_scores_scatter.png")
plot_distributions(scores, y_train, "data_out/lda_scores_distributions.png")

corr = X_train.corr()
print(corr.loc[["Mean", "Median", "Mode"], ["Mean", "Median", "Mode"]].round(2))
X1 = X_train[y_train == 1]
print(X1[["Mean", "Median", "Mode"]].corr().round(2))