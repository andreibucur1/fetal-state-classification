import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import f_classif
import numpy as np
from functions import f_test_predictors
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import os
from sklearn.metrics import confusion_matrix, accuracy_score, cohen_kappa_score, classification_report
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

# res = f_test_predictors(X_train, y_train)
# F_sk, p_sk = f_classif(X_train, y_train)
# print(res.head(5))
# print(np.allclose(res.loc[X_train.columns, "F"], F_sk))


lda = LinearDiscriminantAnalysis()
lda.fit(X_train, y_train)

# print(lda.transform(X_train))

scores = pd.DataFrame(index=X_train.index, columns=["Z1", "Z2"],data=lda.transform(X_train))
# print(scores.head(5))

scores.to_csv("data_out/discriminant_scores.csv", index_label="Id")

res = f_test_predictors(scores, y_train)
F_sk, p_sk = f_classif(scores, y_train)
# print(res)
# print(np.allclose(res.loc[scores.columns, "F"], F_sk))

pred = lda.predict(X_train)
lda_train = pd.DataFrame(
    {"true":y_train, "predicted":pred},
    index = X_train.index,
)

lda_train["correct"] = lda_train["true"] == lda_train["predicted"]
lda_train.to_csv("data_out/lda_train_predictions.csv", index_label="Id")

cm_raw = confusion_matrix(y_train, pred)
cm = pd.DataFrame(index=lda.classes_, columns=lda.classes_, data = cm_raw)
print(cm)

acc_score = accuracy_score(y_train, pred)
print(acc_score)
ck_score = cohen_kappa_score(y_train, pred)
print(ck_score)
classif_report = classification_report(y_train, pred)
print(classif_report)