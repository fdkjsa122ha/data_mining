import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
import itertools
import warnings
warnings.filterwarnings('ignore')

"""
任务2:序列预测。对于某个沙滩,其水温、波浪高度、周期等属性可能会发生周期性变化。

可以根据过去几年观测到的数据预测接下来一段时间的情况。

"""


# ----------------------------- 1. 数据加载与预处理 -----------------------------
def load_and_preprocess(filepath, beach_name):
    data = pd.read_csv(filepath)
    # 去除重复
    data.drop_duplicates(inplace=True)
    # 删除日期缺失的行
    data.dropna(subset=['Measurement_Date_And_Time'], inplace=True)
    # 转换日期列并设为索引
    data['datetime'] = pd.to_datetime(data['Measurement_Date_And_Time'])
    data.sort_values('datetime', inplace=True)
    data.set_index('datetime', inplace=True)
    # 剔除异常波浪高度（-99999.992）
    data = data[data['Wave_Height'] != -99999.992000]
    # 只保留指定沙滩
    data = data[data['Beach_Name'] == beach_name]
    # 剔除2013年数据（样本过少）
    data = data[data.index.year != 2013]
    # 选择目标列（水温）
    temp_series = data['Water_Temperature'].copy()
    return temp_series

# ----------------------------- 2. 按周重采样 -----------------------------
def resample_weekly(series, method='mean'):
    """
    将日数据重采样为周数据
    method: 'mean' 每周平均值, 'last' 每周最后一天值
    """
    if method == 'mean':
        weekly = series.resample('W').mean()
    elif method == 'last':
        weekly = series.resample('W').last()
    else:
        raise ValueError("method must be 'mean' or 'last'")
    # 丢弃缺失的周（如第一周可能不完整）
    weekly.dropna(inplace=True)
    return weekly

# ----------------------------- 3. 平稳性检验与差分 -----------------------------
def check_stationarity(series, title=''):
    """
    输出ADF检验的p值
    """
    result = adfuller(series.dropna())
    p_val = result[1]
    print(f"{title} ADF p-value: {p_val:.6f}")
    if p_val < 0.05:
        print("  序列平稳")
        return True
    else:
        print("  序列非平稳，需要差分")
        return False

def make_stationary(series, max_diff=2):
    """
    自动差分至平稳，返回差分后序列和差分阶数 d
    """
    d = 0
    current = series.dropna().copy()
    while d < max_diff:
        if check_stationarity(current, f"原始/第{d}阶差分"):
            break
        current = current.diff().dropna()
        d += 1
    return current, d

# ----------------------------- 4. 模型定阶（AIC网格搜索） -----------------------------
def select_best_sarima(series, p_range, d, q_range, P_range, D, Q_range, s):
    """
    自动选择SARIMA(p,d,q)(P,D,Q,s) 最优参数（按AIC）
    series: 已平稳序列
    d, D: 非季节和季节差分阶数（已确定）
    s: 季节周期（周数据季节周期可取52，但数据长度短时可不加季节）
    """
    best_aic = np.inf
    best_order = None
    best_seasonal_order = None
    for p, q in itertools.product(p_range, q_range):
        for P, Q in itertools.product(P_range, Q_range):
            try:
                model = SARIMAX(series, order=(p, d, q),
                                seasonal_order=(P, D, Q, s),
                                enforce_stationarity=False,
                                enforce_invertibility=False)
                results = model.fit(disp=False)
                if results.aic < best_aic:
                    best_aic = results.aic
                    best_order = (p, d, q)
                    best_seasonal_order = (P, D, Q, s)
            except:
                continue
    return best_order, best_seasonal_order, best_aic

# ----------------------------- 5. 残差诊断 -----------------------------
def diagnose_residuals(model_results, lags=20):
    resid = model_results.resid
    # Ljung-Box 检验
    lb_test = acorr_ljungbox(resid, lags=lags, return_df=True)
    print("\nLjung-Box 检验 p 值（前10阶）：")
    print(lb_test['lb_pvalue'].head(10))
    # 画残差QQ图和ACF图
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    model_results.plot_diagnostics(fig=fig)
    plt.tight_layout()
    plt.show()
    return lb_test

# ----------------------------- 6. 主流程 -----------------------------
def main():
    # 参数设置
    filepath = r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\3_water_quality\data.csv"
    beach=['Ohio Street Beach', 'Calumet Beach', 'Montrose Beach', 'Osterman Beach', '63rd Street Beach', 'Rainbow Beach']
    beach_name = beach[0]   # 可换成其他沙滩
    
    # 1. 加载日数据
    temp_daily = load_and_preprocess(filepath, beach_name)
    print(f"原始日数据点数: {len(temp_daily)}")
    
    # 2. 重采样为周平均值
    temp_weekly = resample_weekly(temp_daily, method='mean')
    print(f"周数据点数: {len(temp_weekly)}")
    
    # 可视化原始周温度序列
    plt.figure(figsize=(12, 4))
    plt.plot(temp_weekly.index, temp_weekly, marker='o', linestyle='-', label='Weekly Avg Temperature')
    plt.title(f"Water Temperature (Weekly) at {beach_name}")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.grid(True)
    plt.show()
    
    # 3. 平稳性检验（先检验原始周序列）
    check_stationarity(temp_weekly, "原始周温度")
    
    # 4. 差分至平稳（普通差分，因为数据可能不足一年，暂不考虑季节差分）
    # 注意：若数据跨度超过一年且有明显年周期，可考虑季节差分，但此处先做普通差分
    temp_stationary, d = make_stationary(temp_weekly, max_diff=2)
    print(f"最终使用差分阶数 d = {d}")
    
    # 5. 定阶（使用 AIC 搜索 ARIMA 的 p,q）
    # 由于是周数据，可能周期不明显，先使用 ARIMA 而非 SARIMA
    p_range = range(0, 5)
    q_range = range(0, 5)
    best_aic = np.inf
    best_order = None
    for p, q in itertools.product(p_range, q_range):
        try:
            model = ARIMA(temp_stationary, order=(p, 0, q))  # 已差分平稳，d=0
            res = model.fit()
            if res.aic < best_aic:
                best_aic = res.aic
                best_order = (p, 0, q)
        except:
            continue
    print(f"\n最优 ARIMA 阶数 (p,d,q) = {best_order}, AIC = {best_aic:.2f}")
    
    # 6. 用原始周序列（非差分）训练最终模型（ARIMA with order (p, d, q)）
    final_model = ARIMA(temp_weekly, order=(best_order[0], d, best_order[2])).fit()
    print(final_model.summary())
    
    # 7. 残差诊断
    diagnose_residuals(final_model, lags=15)
    
    # 8. 预测未来4周
    forecast_steps = 4
    forecast = final_model.forecast(steps=forecast_steps)
    forecast_index = pd.date_range(start=temp_weekly.index[-1] + pd.Timedelta(days=7), 
                                   periods=forecast_steps, freq='W')
    
    # 绘图：历史周温度 + 预测
    plt.figure(figsize=(12, 5))
    plt.plot(temp_weekly.index, temp_weekly, label='Actual Weekly Temp', marker='o')
    plt.plot(forecast_index, forecast, label='Forecast', marker='s', linestyle='--', color='red')
    plt.title(f"Water Temperature Forecast for Next {forecast_steps} Weeks")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # 输出预测值
    print("\n未来四周预测温度（摄氏度）：")
    for date, temp in zip(forecast_index, forecast):
        print(f"{date.strftime('%Y-%m-%d')}: {temp:.2f}°C")

if __name__ == "__main__":
    main()