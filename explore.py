import pandas as pd

train = pd.read_csv("data/raw/train.csv")
holdout = pd.read_csv("data/raw/holdout_features.csv")

print(train.shape)
print(set(train.columns) - set(holdout.columns))
print(train.duplicated().sum())
print(train["breed_mix"].value_counts())
print(train["village_cluster"].value_counts())
print(train.describe())