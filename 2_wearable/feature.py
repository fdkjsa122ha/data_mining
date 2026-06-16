from preprocess import df
import pandas as pd
import numpy as np

def map_body(body):
    if body=='Head':
        return 'Head'
    else:
        return "Nhead"
df['body_location'] = df['body_location'].apply(map_body)
def map_cat(c):
    if c=='Entertainment':
        return 'Entertainment'
    else:
        return "NEntertainment"
df['category'] = df['category'].apply(map_cat)
def map_city(ci):
    ci1 = ['Issy-les-Moulineaux', 'Taipei']
    ci2 = ['Hong Kong']
    ci3=['Los Angeles', 'Redwood City']
    if ci in ci1:
        return 'ci1'
    elif ci in ci2:
        return 'ci2'
    elif ci in ci3:
        return 'ci3'
    else:
        return 'ci4'
df['company_city'] = df['company_city'].apply(map_city)
def map_state(s):
    if s=='Connecticut':
        return 's1'
    elif s=='NO':
        return 's2'
    else:
        return 's3'
df['company_u_s_state'] = df['company_u_s_state'].apply(map_state)

x=df.drop('price', axis=1)
y=df['price']
# print(x.info())
print(x['body_location'].unique())
print(x['category'].unique())
print(x['company_city'].unique())
print(x['company_u_s_state'].unique())
# print(y.info())
x=np.array(pd.get_dummies(x, drop_first=True))
y=np.array(y).reshape(-1,1)