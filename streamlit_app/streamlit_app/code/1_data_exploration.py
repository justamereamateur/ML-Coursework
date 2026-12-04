import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

#Part A

df = pd.read_csv("MotorBike_Accident_Severity_Analysis.csv")
print("Dataset Shape ", df.shape)
df.head()
print("Dataset information ", df.info())
print("Dataset Description ", df.describe())

df.isnull().sum()
(df.isnull().sum() / len(df)) * 100

df.head()
df.columns

# 1. Dataset shape
print('Shape:', df.shape)

# 2. Column names
print('Columns:', df.columns.tolist())

# 3. Data types
print('\nData types:')
print(df.dtypes)

# 4. Missing values
print('\nMissing values:')
print(df.isnull().sum())
df.dropna()
df.info
df.isnull().sum()
df.shape
df.head()
df.nunique()
s = df.apply(lambda c: c.value_counts().to_dict())
display(s)
under_18_counts = (
    df.loc[df["Biker_Age"] < 18, "Biker_Age"]
    .value_counts()
    .sort_index())
print(under_18_counts)

#Part B
df.shape
stats = df.describe()
display(stats)

numcol = df.select_dtypes(include = ['float64', 'int64'])
cormat = numcol.corr()
display(cormat)


catcol = df.describe(include=['object', 'category'])
display(catcol)

cat_uniques = df.select_dtypes(exclude="number").apply(lambda col: col.dropna().unique())
print(cat_uniques.to_string())

cat_value_counts = (
    df.select_dtypes(include=["object", "string", "category"])
    .apply(lambda col: col.value_counts(dropna=False).to_dict())
)
print(cat_value_counts.to_string())

sns.heatmap(cormat, annot = True)
plt.show()

df.select_dtypes(include = ['float64', 'int64']).hist(figsize = (10, 10))
plt.tight_layout()
plt.show()
