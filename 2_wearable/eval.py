from sklearn.model_selection import cross_val_score, KFold, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, make_scorer
import numpy as np
from feature import x,y
import matplotlib.pyplot as plt

"""
数据集说明:这个数据集包含了583个可穿戴设备的属性(穿戴位置、风格、 生产公司、所在国家)和价格
任务:回归。用可穿戴设备的属性预测其价格,但是数据量太小且属性太过 单一

"""

# 用中位数来猜
baseline=np.median(y)
print(np.mean((y - baseline)**2))# 5519.371

# # model = LinearRegression()
# # model = SVR()
model = RandomForestRegressor(n_estimators=200, max_depth=30, min_samples_split=5, min_samples_leaf=1, max_features='sqrt', random_state=42)
mse_scorer = make_scorer(lambda y_true, y_pred: mean_squared_error(y_true, y_pred))
kf = KFold(n_splits=6, shuffle=True, random_state=42)
scores = cross_val_score(model, x, y, cv=kf, scoring=mse_scorer)
print("每折 MSE:", scores)
print("平均 MSE:", scores.mean())
# 每折 MSE: [8054.35572233 2864.90871369 3668.24083095 3081.54826374 3844.2192964
#  6679.19162036]
# 平均 MSE: 4698.744074578611