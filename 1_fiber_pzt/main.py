from train_test_data import x_train,x_test,y_train,y_test
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import cross_val_score,GridSearchCV

"""
项目名称：传感信号分类模型
版本：3.0
作者：autoecho
日期：2026年5月2日

描述：
    通过对采集到的传感信号进行预处理，提取不同信号的特征，实现对信号的分类。其中采样率为2000Hz，两分钟总共有24000个点
    特征选择（按重要性排序）： rms, std_dev,spectral_centroid, energy,   variance, wp_energy[0], wp_energy[7], zcr   
    增加交叉验证、数据增强等功能        

特征：
    features_in_chinese = [
    "均值",               # mean
    "方差",               # variance
    "标准差",             # std_dev
    "均方根",             # rms
    "偏度",               # skewness
    "峰度",               # kurtosis
    "频谱质心",           # spectral_centroid
    "过零率",             # zcr (Zero-Crossing Rate)
    "最大频率",           # max_freq
    "频谱带宽",           # spectral_bandwidth
    "峰值因子",           # peak_factor
    "脉冲因子",           # pulse_factor
    "能量",               # energy
    "小波能量 1",   # wp_energy_1
    "小波能量 2",   # wp_energy_2
    "小波能量 3",   # wp_energy_3
    "小波能量 4"    # wp_energy_4
    ]    

文档说明：
    init.py:用于初始化，导入必要的库，定义采样率等全局信息
    preprocess.py:进行信号的预处理，用于后续特征提取
    feature_extractor.py:特征提取函数，用于提取特征
    convert_to_feature.py:准备数据，构建输入数据与标签，用于后续训练集与测试集的划分
    train_test_data.py:测试分类器用，划分训练集与测试集用于后续训练模型
    main.py:主函数，用分类器进行分类，后续可直接load模型实时进行识别
    other文件夹中是前期编写代码时用的，可丢弃

"""

def SVM_classify(x_train,y_train,x_test):
    scaler = StandardScaler()# 标准归一化加速模型收敛，提高稳定性
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    # 找到最优超参数
    # clf=SVC()
    # param_grid = {
    # 'C': [0.1, 1, 10, 100],                # 正则化参数
    # 'kernel': ['linear', 'rbf', 'poly'],   # 核函数类型
    # 'gamma': ['scale', 'auto', 0.01, 0.1], # 核函数的系数
    # 'degree': [3, 4, 5]                    # 多项式核的度数（只有在 kernel='poly' 时有效）
    # }
    # grid_search = GridSearchCV(clf, param_grid, cv=5, n_jobs=-1, verbose=2)
    # grid_search.fit(x_train, y_train)
    # print("Best Parameters found: ", grid_search.best_params_)
    # print("Best Score found: ", grid_search.best_score_)
    clf=SVC(C=10,degree=3,gamma=0.1,kernel='rbf')
    clf.fit(x_train,y_train)
    y_pred=clf.predict(x_test)

    print('-'*50)
    print('精确率：', metrics.precision_score(y_test,y_pred,average='macro'))
    print('召回率：', metrics.recall_score(y_test,y_pred,average='macro'))
    print('F1分数：', metrics.f1_score(y_test,y_pred,average='macro'))
    print('-'*50)

    # print(np.mean(cross_val_score(clf,x_train,y_train.ravel(),cv=5)))
    # 分类报告
    # print(metrics.classification_report(y_test, y_pred))

    # datafr = pd.DataFrame(metrics.confusion_matrix(y_test,y_pred,labels=[0,1,2,3,4,5]),columns=np.unique(y_test),index=np.unique(y_test))
    # datafr.index.name = 'True Label'
    # datafr.columns.name = 'Predicted Label'
    # sns.heatmap(datafr, annot=True, fmt='d', cmap='Blues')
    # plt.show()
    
def random_forest(x_train,y_train,x_test):
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    selector = SelectKBest(f_classif, k='all')# 基于方差选择最好的特征
    x_train_selected = selector.fit_transform(x_train_scaled, y_train)# 加过发现特征没改变，说明同样重要，可以查看特征重要性的程度
    x_test_selected = selector.transform(x_test_scaled)
    # print([i for i in sorted(list(enumerate(selector.scores_)),key=lambda x:x[1])])# 查看比较好的特征
    # rf = RandomForestClassifier(random_state=42)
    # # 定义超参数空间
    # param_grid = {
    #     'n_estimators': [100, 200, 500],
    #     'max_depth': [5, 10, 20, None],
    #     'min_samples_split': [2, 5, 10],
    #     'min_samples_leaf': [1, 2, 4]
    # }
    # grid_search = GridSearchCV(rf, param_grid, cv=5, verbose=0, n_jobs=-1)
    # grid_search.fit(x_train, y_train)
    # print("Best Parameters found: ", grid_search.best_params_)
    # print("Best Cross-validation score: ", grid_search.best_score_)

    clf = RandomForestClassifier(max_depth=20, min_samples_leaf=1, min_samples_split=5, n_estimators=200)
    clf.fit(x_train_selected, y_train)
    joblib.dump(scaler, r'F:\1_project_store\1_代码_study\7_sensor_signal\v2\scaler.pkl')
    joblib.dump(selector, r'F:\1_project_store\1_代码_study\7_sensor_signal\v2\selector.pkl')
    joblib.dump(clf,r"F:\1_project_store\1_代码_study\7_sensor_signal\v2\rmodel.pkl")
    y_pred = clf.predict(x_test_selected)
    # 输出结果
    print('-'*50)
    print('精确率：', metrics.precision_score(y_test,y_pred,average='macro'))
    print('召回率：', metrics.recall_score(y_test,y_pred,average='macro'))
    print('F1分数：', metrics.f1_score(y_test,y_pred,average='macro'))
    print('-'*50)

    # 分类报告
    # print(metrics.classification_report(y_test, y_pred))

    # # 混淆矩阵
    # unique_labels = np.unique(y_test)
    # cm = metrics.confusion_matrix(y_test, y_pred, labels=unique_labels)
    # datafr = pd.DataFrame(cm, columns=unique_labels, index=unique_labels)
    # sns.heatmap(datafr, annot=True, fmt='d', cmap='Blues')
    # plt.show()

def logic_classify(x_train,y_train,x_test):
    scaler = StandardScaler()# 标准归一化加速模型收敛，提高稳定性
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    # 找到最优超参数
    # clf=LogisticRegression()
    # param_grid = {
    # 'C': [0.1, 1, 10, 100],                # 正则化参数
    # 'penalty': ['l1', 'l2'],               # 正则化方式
    # 'solver': ['liblinear', 'saga']        # 优化算法
    # }     
    # grid_search = GridSearchCV(clf, param_grid, cv=5, n_jobs=-1, verbose=0)
    # grid_search.fit(x_train, y_train)
    # print("Best Parameters found: ", grid_search.best_params_)
    # print("Best Score found: ", grid_search.best_score_)

    clf=LogisticRegression(C=10,penalty='l2',solver='saga')
    clf.fit(x_train,y_train)
    y_pred = clf.predict(x_test)
    # 输出结果
    print('-'*50)
    print('精确率：', metrics.precision_score(y_test,y_pred,average='macro'))
    print('召回率：', metrics.recall_score(y_test,y_pred,average='macro'))
    print('F1分数：', metrics.f1_score(y_test,y_pred,average='macro'))
    print('-'*50)

def decision_tree(x_train,y_train,x_test):
    from sklearn.tree import DecisionTreeClassifier
    scaler = StandardScaler()# 标准归一化加速模型收敛，提高稳定性
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    # # 找到最优超参数
    # clf=DecisionTreeClassifier()
    # param_grid = {
    # 'criterion': ['gini', 'entropy','log_loss'],           # 分裂标准
    # 'max_depth': [None, 10, 20, 30, 40],        # 最大深度
    # 'min_samples_split': [2, 5, 10],            # 最小分裂样本数
    # 'min_samples_leaf': [1, 2, 4],              # 最小叶子节点样本数
    # 'max_features': ['auto', 'sqrt', 'log2'],   # 最大特征数
    # 'max_leaf_nodes': [None, 10, 20, 30],       # 最大叶子节点数
    # 'splitter': ['best', 'random']              # 分裂策略
    # }
    # grid_search = GridSearchCV(clf, param_grid, cv=5, n_jobs=-1, verbose=0)
    # grid_search.fit(x_train, y_train)
    # print("Best Parameters found: ", grid_search.best_params_)
    # print("Best Score found: ", grid_search.best_score_)

    dt=DecisionTreeClassifier(criterion='log_loss', max_depth=30, max_features='log2', max_leaf_nodes=None, min_samples_leaf=1, min_samples_split=2, splitter='best')
    dt.fit(x_train,y_train)# 输入也可以是pandas类型
    y_pred = dt.predict(x_test)
    # 输出结果
    print('-'*50)
    print('精确率：', metrics.precision_score(y_test,y_pred,average='macro'))
    print('召回率：', metrics.recall_score(y_test,y_pred,average='macro'))
    print('F1分数：', metrics.f1_score(y_test,y_pred,average='macro'))
    print('-'*50)

def boosting(x_train,y_train,x_test):
    from sklearn.ensemble import GradientBoostingClassifier
    scaler = StandardScaler()# 标准归一化加速模型收敛，提高稳定性
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    # 找到最优超参数
    # clf=GradientBoostingClassifier()
    # param_grid = {
    #     'n_estimators': [50, 100, 200],                  # 基学习器数量
    #     'learning_rate': [0.01, 0.1, 0.2],               # 学习率
    #     'max_depth': [3, 4, 5],                           # 树的最大深度
    #     'min_samples_split': [2, 5, 10],                  # 拆分节点的最小样本数
    #     'min_samples_leaf': [1, 2, 4],                    # 叶子节点的最小样本数
    #     'subsample': [0.7, 0.8, 1.0],                     # 样本子集的比例
    #     'max_features': ['auto', 'sqrt', 'log2'],         # 最大特征数
    #     'loss': ['deviance', 'log_loss']               # 损失函数
    # }
    # grid_search = GridSearchCV(clf, param_grid, cv=5, n_jobs=-1, verbose=0)
    # grid_search.fit(x_train, y_train)
    # print("Best Parameters found: ", grid_search.best_params_)
    # print("Best Score found: ", grid_search.best_score_)

    gdt=GradientBoostingClassifier(learning_rate=0.2, loss='log_loss', max_depth=3, max_features= 'log2', min_samples_leaf=4, min_samples_split=2, n_estimators= 200, subsample=1.0)
    gdt.fit(x_train,y_train)
    y_pred = gdt.predict(x_test)
    # 输出结果
    print('-'*50)
    print('精确率：', metrics.precision_score(y_test,y_pred,average='macro'))
    print('召回率：', metrics.recall_score(y_test,y_pred,average='macro'))
    print('F1分数：', metrics.f1_score(y_test,y_pred,average='macro'))
    print('-'*50)

def PCA_visu(x_train,y_train):
    from sklearn.decomposition import PCA
    scaler = StandardScaler()# 标准归一化加速模型收敛，提高稳定性
    x_train = scaler.fit_transform(x_train)
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(x_train)
    # #可视化
    # fig=plt.figure(figsize=(10, 10))
    # ax = fig.add_subplot(111, projection='3d')
    # ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2],c=y_train,cmap='viridis',s=4)
    # ax.set_xlabel('PC1')
    # ax.set_ylabel('PC2')
    # ax.set_zlabel('PC3')
    # plt.title('PCA (n_components=3)')
    # plt.show()

    features_in_chinese =['均值', 
                          '方差', 
                          '标准差', 
                          '均方根值', 
                          '偏度', 
                          '峰度', 
                          '频谱质心', 
                          '过零率', 
                          '最大幅值对应频率', 
                          '频谱带宽', 
                          '峰值因子', 
                          '脉冲因子', 
                          '能量', 
                          '小波包频带1能量', 
                          '小波包频带2能量', 
                          '小波包频带3能量', 
                          '小波包频带4能量', 
                          '小波包频带5能量', 
                          '小波包频带6能量', 
                          '小波包频带7能量', 
                          '小波包频带8能量'
                          ]
    # 获取主成分的方差解释比例
    explained_variance_ratio = pca.explained_variance_ratio_
    print("各主成分的方差解释比例:", explained_variance_ratio)

    # 获取每个主成分的载荷
    loadings = pca.components_
    print("主成分的载荷 (每个主成分对原始特征的贡献):")
    print(pd.DataFrame(loadings))

    # 如果你想查看特征的重要性，可以查看载荷的绝对值大小
    importance = np.abs(loadings).sum(axis=0)
    d=[(i,v) for i,v in enumerate(importance)]
    print("每个特征的重要性 (绝对载荷之和):")
    for i,_ in sorted(d,key=lambda x: x[1]):
        print(features_in_chinese[i])

if __name__=='__main__':
    # SVM_classify(x_train,y_train,x_test)
    # random_forest(x_train,y_train,x_test)
    # logic_classify(x_train,y_train,x_test)
    # decision_tree(x_train,y_train,x_test)
    # boosting(x_train,y_train,x_test)
    PCA_visu(x_train,y_train)