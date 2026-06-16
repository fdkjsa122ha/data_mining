from sklearn.cluster import KMeans, DBSCAN
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import seaborn as sns
from preprocess import data, clasify
from icecream import ic
"""
任务3:聚类。给定测试数据,将其聚类,看看每一个类是否对应于一个海滩。

"""

data=clasify(data).dropna()

x=data.drop('Beach_Name', axis=1)
x=pd.get_dummies(x, drop_first=False)
print(x.info())
y=data['Beach_Name']
kmeans = KMeans(n_clusters = 6, n_init = 'auto') # n_init(number of iterations for clsutering)
kmeans.fit(x)
clusters = kmeans.labels_
df_plot = data.copy()
df_plot['Cluster'] = clusters
counts2 = pd.crosstab(df_plot['Cluster'], df_plot['Beach_Name'])
print(counts2)