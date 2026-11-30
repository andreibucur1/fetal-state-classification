import pandas as pd
from sklearn.model_selection import train_test_split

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
print(d.columns.is_unique)

#final predictors
predictors = list(d.loc[:, "LB":"Tendency"].columns) #name of the columns
X = d[predictors].astype(float) #values
y = d["NSP"].astype(int) #target

# print(X.shape, y.shape)



#splitting the dataset in train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y) #included stratify to keep the proportions across train and test splits
print(X_train.shape, X_test.shape)
print(y_train.value_counts(normalize=True))
print(y_test.value_counts(normalize=True))


train = pd.concat([X_train, y_train], axis = 1)
train.to_csv('data_in/CTG.csv', index_label="Id")
X_test.to_csv("data_in/CTG_apply.csv", index_label="Id")
y_test.to_csv("data_in/CTG_apply_real.csv", index_label="Id")

