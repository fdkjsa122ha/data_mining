import pandas as pd

# Function to calculate missing values by column 
def missing_values_table(df) : 
    # Total missing values 
    mis_val = df.isnull().sum()  
    # Percentage of missing values 
    mis_val_percent = 100 * df.isnull().sum()/len(df)
    # Make a table with the results 
    mis_val_table = pd.concat([mis_val, mis_val_percent], axis=1) 
    # Rename the columns 
    mis_val_table_ren_columns = mis_val_table.rename(columns = {0 : 'Missing Values', 1:'%of Total Values'} ) 
    # Sort the table by percentage of missing descending 
    mis_val_table_ren_columns = mis_val_table_ren_columns[mis_val_table_ren_columns.iloc[:,1]!=0].sort_values('%of Total Values', ascending=False).round (1) 
    # Print some summary information 
    print ("Your selected dataframe has " + str (df.shape [1]) + " columns. \n" 
           "There are " + str (mis_val_table_ren_columns.shape [0]) + 
           "columns that have missing values. ")
    # Return the dataframe with missing information 
    return mis_val_table_ren_columns

import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.tsa.api as smt


def tsplot(y, lags=None, title="", figsize=(14, 8)):
    fig = plt.figure(figsize=figsize)
    layout = (2, 2)
    ts_ax = plt.subplot2grid(layout, (0, 0))
    hist_ax = plt.subplot2grid(layout, (0, 1))
    acf_ax = plt.subplot2grid(layout, (1, 0))
    pacf_ax = plt.subplot2grid(layout, (1, 1))
    y.plot(ax=ts_ax)
    ts_ax.set_title(title)
    y.plot(ax=hist_ax, kind='hist', bins=25)
    hist_ax.set_title("Histogram")
    # ACF 自相关图
    smt.graphics.plot_acf(y, lags=lags, ax=acf_ax)
    # PACF 偏自相关图
    smt.graphics.plot_pacf(y, lags=lags, ax=pacf_ax)
    # 设置 x 轴起点
    for ax in [acf_ax, pacf_ax]:
        ax.set_xlim(0)
    sns.despine()
    plt.tight_layout()
    return ts_ax, acf_ax, pacf_ax