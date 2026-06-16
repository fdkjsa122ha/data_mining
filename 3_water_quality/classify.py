import pandas as pd
import numpy as np
from icecream import ic
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV
from preprocess import clasify, data
from sklearn.ensemble import RandomForestClassifier


data=clasify(data)
x=data.drop('Beach_Name', axis=1)
x=pd.get_dummies(x, drop_first=False)
y=data['Beach_Name']
data=pd.concat([x, y], axis=1)
ic(x.info())

kf = KFold(n_splits=10, shuffle=True, random_state=42)  # 5折，可修改
clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=30,
    min_samples_split=5,
    min_samples_leaf=1,
    max_features='sqrt',
    random_state=42
)
scores = cross_val_score(clf, x, y, cv=kf, scoring='accuracy')
print("每折准确率:", scores)
print("平均准确率:", scores.mean())
# 74597