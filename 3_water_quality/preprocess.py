import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from icecream import ic

"""
数据说明:这个数据集统计了在芝加哥的若干个海滩中传感器每日测试的数据,这些数据包括日期、水温、浑浊度、
换能器深度(m)、波浪高度(m)、波浪周期(s)、传感器电池剩余情况 这些属性。一共34924条数据。

任务1:多分类。每个海滩的属性有差异,可以根据这些差异训练分类器完 、成对不同海滩的分类操作。
"""

data = pd.read_csv(r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\3_water_quality\data.csv")
def basic_info(data):
    ic(data.info())
    col=data.columns
    for i in range(len(col)):
        ic(col[i])
        ic(data[col[i]].unique())
def clasify(data):
    # 去掉重复值
    data.drop_duplicates(inplace=True)
    #去掉异常数据
    data.drop(index=data[data['Measurement_Date_And_Time'].isnull()].index, inplace=True)
    # 去掉'Measurement_ID'与前面的特征重复
    data.drop('Measurement_ID', axis=1, inplace=True)
    # 分类海滩与传感器电池电量无关
    # data.drop('Battery_Life', axis=1, inplace=True)
    # 将测量时间进行分类,每一年的气候变化也会不一样，季节也会不一样，
    # 格式ISO 8601所以pd.to_datetime
    data['datetime'] = pd.to_datetime(data['Measurement_Date_And_Time'])
    data['YY'] = data['datetime'].dt.strftime('%y')
    data.drop(index=data.loc[data['YY']=='13', :].index, inplace=True)#13年的太少了
    data['MM'] = data['datetime'].dt.strftime('%m')
    data['TT'] = data['datetime'].dt.strftime('%H')
    def month_to_season(mmdd):
        month = int(str(mmdd)[:2])  # 提取前两位
        if month in [5]:
            return 'Late Spring'
        elif month in [6, 7]:
            return 'Early Summer'
        elif month in [8]:
            return 'Late Summer'
        elif month in [9, 10]:
            return 'Autumn'
    data['season'] = data['MM'].apply(month_to_season)
    def hour_to_period(h):
        h = int(h)
        if 0 <= h <= 5:
            return 'Late Night'
        elif 6 <= h <= 11:
            return 'Morning'
        elif 12 <= h <= 17:
            return 'Afternoon'
        elif 18 <= h <= 21:
            return 'Evening'
        else:  # 22, 23
            return 'Night'
    data['time_period'] = data['TT'].apply(hour_to_period)
    # 温度划分
    # quantiles = np.linspace(0, 1, 17) 
    # bins = data['Water_Temperature'].quantile(quantiles).values
    # labels = [f't{i}' for i in range(1, len(bins))]
    # data['Water_Temp_Category'] = pd.cut(data['Water_Temperature'], bins=bins, labels=labels)

    # 传感器深度划分，缺失值太多删掉
    # quantiles = np.linspace(0, 1, 17) 
    # bins = data['Transducer_Depth'].quantile(quantiles).values
    # labels = [f'D{i}' for i in range(1, len(bins))]
    # data['Transducer_Depth_category'] = pd.cut(data['Transducer_Depth'], bins=bins, labels=labels)

    # 浪高度:去除极端值
    data.drop(index=data[data['Wave_Height']==-99999.992000].index, inplace=True)
    ic(data['Wave_Height'].describe())
    # 浪高度划分
    # quantiles = np.linspace(0, 1, 10) 
    # bins = data['Wave_Height'].quantile(quantiles).values
    # labels = [f'Q{i}' for i in range(1, len(bins))]
    # data['Water_Height_Category'] = pd.cut(data['Wave_Height'], bins=bins, labels=labels)

    # 浑浊度
    # quantiles = np.linspace(0, 1, 17)
    # bins = data['Turbidity'].quantile(quantiles).values
    # labels = [f'T{i}' for i in range(1, len(bins))]
    # data['Turbidity_cat'] = pd.cut(data['Turbidity'], bins=bins, labels=labels)

    data.drop(['MM', 'TT', 'datetime', 'Measurement_Date_And_Time'], axis=1, inplace=True)
    return data


if __name__=='__main__':
    print("*"*100)
    # ic(data.info())
    data=clasify(data)
    # basic_info(data)

    # 海滩名字对应表格
    # print(pd.crosstab(data['Turbidity_cat'], data['Beach_Name']))
    # from tools import missing_values_table
    # print(missing_values_table(data))
    
    # b = data['Wave_Period'].unique()
    # fig, axes = plt.subplots(len(b), 1, figsize=(10, 5*len(b)))
    # cross_tab = pd.crosstab(data['Turbidity_cat'], data['Beach_Name'])
    # sns.heatmap(cross_tab, annot=True, fmt='d', cmap='YlGnBu')
    # plt.title('Category1 vs Category2')
    # plt.show()

    # plt.tight_layout()
    # plt.show()
    # ic(data.info())
    # ic(data[data['Water_Temperature'].isnull()])
    # ic(data['Water_Temperature'].duplicated())
    # ic(clasify(data).info())
    print("*"*100)