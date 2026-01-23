import pandas as pd
data = pd.read_csv("D:\mushrooms.csv")
print(data.head())
print(data.isnull().sum())