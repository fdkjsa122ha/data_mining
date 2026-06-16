from preprocess import preprocess, data
import pandas as pd
import numpy as np
from icecream import ic
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

"""
3-分类。根据每个场景下传感器记录的值以及该场景属于哪一类来提取特征、建立模型进行分类

"""

data=preprocess(data)
x=data.drop('class', axis=1)
x=pd.get_dummies(x)
y=data['class']

kf = KFold(n_splits=10, shuffle=True, random_state=42)  # 5折，可修改
clf=SVC()
# clf = RandomForestClassifier(
#     n_estimators=200,
#     max_depth=30,
#     min_samples_split=5,
#     min_samples_leaf=1,
#     max_features='sqrt',
#     random_state=42,
#     n_jobs=-2
# )
scores = cross_val_score(clf, x, y, cv=kf, scoring='accuracy')
print("每折准确率:", scores)
print("平均准确率:", scores.mean())