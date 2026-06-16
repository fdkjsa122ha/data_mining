import pandas as pd
import numpy as np
from icecream import ic
import matplotlib.pyplot as plt
import seaborn as sns
from tools import remove_collinear_features

"""
数据预处理。8个气体传感器、1个湿度传感器和1个温度传感器之间的测试值的范围存在较大的差异，可以做一些处理

"""

data=pd.read_csv(r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\4_gas_monitor\HT_Sensor_dataset.dat", sep='\\s+')
cat=pd.read_csv(r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\4_gas_monitor\HT_Sensor_metadata.dat", sep='\\s+')
def preprocess(data):
    def map_class(id):
        wine=[ 1,  2,  4,  6,  8, 12, 14, 19, 20, 23, 24, 25, 26, 28, 29, 31, 32, 36, 37, 38, 41, 42, 44, 45, 46, 49, 50, 53, 54, 56, 58, 61, 64, 66, 67, 68]
        banana=[0,  3,  5,  7,  9, 10, 11, 13, 15, 16, 17, 18, 21, 22, 27, 30, 33, 34, 35, 39, 40, 43, 47, 48, 51, 52, 55, 57, 59, 60, 62, 63, 65]
        background=[69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99]
        if id in wine:
            return 'wine'
        elif id in banana:
            return 'banana'
        elif id in background:
            return 'background'
    data['class']=data['id'].apply(map_class)
    data.drop(['id', 'time'], axis=1, inplace=True)
    data= remove_collinear_features(data, 0.8)
    quantiles = np.linspace(0, 1, 8) 
    bins = data['Temp.'].quantile(quantiles).values
    labels = [f'T{i}' for i in range(1, len(bins))]
    data['Temp_Category'] = pd.cut(data['Temp.'], bins=bins, labels=labels)

    # quantiles = np.linspace(0, 1, 8) 
    bins = data['Humidity'].quantile(quantiles).values
    labels = [f'H{i}' for i in range(1, len(bins))]
    data['Humidity_Category'] = pd.cut(data['Humidity'], bins=bins, labels=labels)

    # quantiles = np.linspace(0, 1, 8) 
    bins = data['R8'].quantile(quantiles).values
    labels = [f'R8{i}' for i in range(1, len(bins))]
    data['R8_Category'] = pd.cut(data['R8'], bins=bins, labels=labels)

    # quantiles = np.linspace(0, 1, 8) 
    bins = data['R7'].quantile(quantiles).values
    labels = [f'R7{i}' for i in range(1, len(bins))]
    data['R7_Category'] = pd.cut(data['R7'], bins=bins, labels=labels)

    # quantiles = np.linspace(0, 1, 8) 
    bins = data['R6'].quantile(quantiles).values
    labels = [f'R6{i}' for i in range(1, len(bins))]
    data['R6_Category'] = pd.cut(data['R6'], bins=bins, labels=labels)
    
    # quantiles = np.linspace(0, 1, 8) 
    bins = data['R5'].quantile(quantiles).values
    labels = [f'R5{i}' for i in range(1, len(bins))]
    data['R5_Category'] = pd.cut(data['R5'], bins=bins, labels=labels)

    # quantiles = np.linspace(0, 1, 8) 
    bins = data['R2'].quantile(quantiles).values
    labels = [f'R2{i}' for i in range(1, len(bins))]
    data['R2_Category'] = pd.cut(data['R2'], bins=bins, labels=labels)
    
    # quantiles = np.linspace(0, 1, 8) 
    bins = data['R1'].quantile(quantiles).values
    labels = [f'R1{i}' for i in range(1, len(bins))]
    data['R1_Category'] = pd.cut(data['R1'], bins=bins, labels=labels)
    data.drop(['R1', 'R2', 'R7', 'R8', 'R5', 'R6', 'Temp.', 'Humidity'], axis=1, inplace=True)
    return data

def eda(data):
    # cat=data['class'].unique()
    # for i in range(len(cat)):
    #     sns.kdeplot(data.loc[data['class']==cat[i],'R8'],fill=True,label=cat[i])
    # plt.legend()
    # plt.show()
    data.drop_duplicates(inplace=True)
    def map_class(id):
        wine=[ 1,  2,  4,  6,  8, 12, 14, 19, 20, 23, 24, 25, 26, 28, 29, 31, 32, 36, 37, 38, 41, 42, 44, 45, 46, 49, 50, 53, 54, 56, 58, 61, 64, 66, 67, 68]
        banana=[0,  3,  5,  7,  9, 10, 11, 13, 15, 16, 17, 18, 21, 22, 27, 30, 33, 34, 35, 39, 40, 43, 47, 48, 51, 52, 55, 57, 59, 60, 62, 63, 65]
        background=[69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99]
        if id in wine:
            return 'wine'
        elif id in banana:
            return 'banana'
        elif id in background:
            return 'background'
    data['class']=data['id'].apply(map_class)
    data.drop(['id', 'time'], axis=1, inplace=True)
    data= remove_collinear_features(data, 0.8)
    ic(data.info())
    ic(data['Temp.'].describe())
    quantiles = np.linspace(0, 1, 8) 
    bins = data['Temp.'].quantile(quantiles).values
    labels = [f'T{i}' for i in range(1, len(bins))]
    data['Temp_Category'] = pd.cut(data['Temp.'], bins=bins, labels=labels)
    ic(data['Temp_Category'].describe())


if __name__=='__main__':
    # ic(data.info())
    # ic(cat.info())
    ic(preprocess(data).info())
    # eda(data)
    