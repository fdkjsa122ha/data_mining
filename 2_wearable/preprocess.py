import pandas as pd
import numpy as np
from icecream import ic

"""
    该模块用于数据清洗，填充缺失值，数据类型转换
"""

data = pd.read_csv(r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\2_wearable\wearables_dfe.csv")

# 各不相同直接去掉, company_mapping_location与company_city重复
data.drop(['id','image','duplicates_note_1', 'link', 'company_url', 'name', 'company_mapping_location'],axis=1,inplace=True)
# 去掉price为null的,同时解决分布右偏问题
data.drop(index=data[data['price'].isnull()].index, inplace=True)
# 此时source没用了
data.drop('source', axis=1, inplace=True)
# 去掉nan太多的
data.drop(index=data[data['company_country'].isnull()].index, inplace=True)
data.drop(index=data[data['category'].isnull()].index, inplace=True)
ic(data['company_u_s_state'].isnull().sum())# 总共95个
data.loc[data['company_u_s_state'].isnull(),'company_u_s_state']='NO'
# 将'price'变为float类型,原先是$44.99或$499
data['price']=data['price'].str.extract(r'(\d+(?:\.\d+)?)').astype('float32')
# 去除重复值
df=data.drop_duplicates()
# 待选：去除具有稀疏特征的样本
for i in df.columns:
    c= df[i].value_counts()
    keep=c[c>1].index
    df=df[df[i].isin(keep)]
    ic(df.info())

# 去除可能的错误
df.drop(index=df[df['company_name']=='Mio'].index, inplace=True)
df.drop(index=df[df['company_name']=='Mota'].index, inplace=True)
df.drop(index=df[df['company_name']=='Bowflex'].index, inplace=True)

# 去除无用特征
df.drop(['company_name','company_country'], axis=1, inplace=True)

# 查看基础信息
df= df.reset_index(drop=True)
ic(df.info())
for i in df.columns:
    ic(df[i].value_counts())
