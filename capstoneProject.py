import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns



df = pd.read_csv("penguins_size.csv")

#display first 10 rows
print(df.head(10))

#display shape
print(df.shape)

#display last few rows
print(df.tail())

#check for no values
print(df.isnull().sum())

#display data basic stats
print(df.describe())

#display data types
print(df.dtypes)

#sidplay data info
print(df.info())

#display all stats
print(df.info())

#display correlation
print(df.corr(numeric_only=True))

# creat heatmap of correlations
sns.heatmap(df.corr(numeric_only=True),annot=True)
plt.show()

#crear histograms
df.select_dtypes(include=[np.number]).hist(figsize=(12,8))
plt.show()


df.select_dtypes(include=[np.number]).plot(kind='box', subplots=True, layout=(3,2),sharex=False,sharey=False,figsize=(8,12))
plt.show()

#display value counts
print(df.sex.value_counts())
print(df.island.value_counts())
print(df.species.value_counts())

#creat count plot
sns.countplot(data=df, x='sex')
plt.show()

sns.countplot(data=df, x='island')
plt.show()

sns.countplot(data=df, x='sex',hue='species')
plt.show()

sns.countplot(data=df,x='sex',hue='species')
plt.show()

sns.countplot(data=df, x='island',hue='species')
plt.show()

sns.countplot(data=df, x='island',hue='sex')
plt.show()

#create paiplot
sns.pairplot(data=df,hue='species')
plt.show()