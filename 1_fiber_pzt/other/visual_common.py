import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import pywt
import scipy
from scipy.signal import medfilt
from icecream import ic

l=[r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\concat\正常情况\id_1_data.npy",
r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\concat\液体泄漏\id_2_data.npy",
r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\concat\机械挖掘\id_3_data(400).npy",
r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\concat\机械挖掘\id_3_data(300).npy",
r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\concat\机械挖掘\id_3_data(200).npy",
r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\concat\人为干扰\id_4_data(100).npy"]

sample_frequency=2000# 更接近真实值
T=1/sample_frequency

def load_signal(file_path):
    signal=np.load(file_path)
    signal_size=signal.shape[0]
    t = np.arange(0, signal_size)*T
    return signal,signal_size,t

def signal_fft(signal,num,T):
    f=np.fft.fftfreq(num,T)[:num//2]# 生成频率轴
    fft=np.abs(np.fft.fft(signal)[:num//2])# 生成fft后的值
    return f,fft

def butt_low_pass(noisy_signal,fs,cutoff=500):
    order = 4  # 滤波器阶数
    b, a = signal.butter(order, cutoff / (0.5 * fs), btype='low')
    # 对信号进行滤波
    return signal.filtfilt(b, a, noisy_signal)

def wavelet_proce(noisy_signal):
    # 选择小波类型和分解层数
    coeffs = pywt.wavedec(noisy_signal, 'db6', level=3)
    # 提取小波分解的系数
    ca3, cd3, cd2, cd1 = coeffs
    # 阈值去噪（软阈值）
    threshold = 0.01  # 设置阈值
    cd3 = pywt.threshold(cd3, threshold, mode='soft')
    cd2 = pywt.threshold(cd2, threshold, mode='soft')
    cd1 = pywt.threshold(cd1, threshold, mode='soft')
    denoised_signal = pywt.waverec([ca3, cd3, cd2, cd1], 'db6')
    return denoised_signal

def preprocess_signal(origin_signal,num,t,fs=sample_frequency):
    #去除偏移
    signal1=medfilt(origin_signal,kernel_size=3)#kernel_size不宜太大
    coeffs = np.polyfit(t, origin_signal, deg=7)   
    trend = np.polyval(coeffs, t)
    signal1=signal1-trend
    return butt_low_pass(signal1,fs)

def feature_finding(signal_list,fs=sample_frequency,T=T):
    plt.rcParams['font.sans-serif'] = ['FangSong']  # 指定默认字体为仿宋
    plt.rcParams['axes.unicode_minus'] = False     # 解决负号显示为方块的问题
    plt.rcParams['figure.dpi']=400
    fig, ax = plt.subplots()  # 创建一个子图
    data=[]
    for i in signal_list:
        origin_signal,num,t=load_signal(i)
        signal2 =preprocess_signal(origin_signal,num,t)

        f,fft=signal_fft(signal2,num,T)
        mean = np.mean(signal2)
        variance = np.var(signal2)
        std_dev = np.std(signal2)
        rms = np.sqrt(np.mean(signal2**2))
        skewness = scipy.stats.skew(signal2)
        kurtosis = scipy.stats.kurtosis(signal2)
        spectral_centroid = np.sum(f * fft) / np.sum(fft)
        max_freq=np.argmax(fft)/(num*T)
        zcr = np.sum(np.abs(np.diff(np.sign(signal2))) > 0) / (num - 1)

         # 新增特征1：频谱带宽
        spectral_bandwidth = np.sqrt(np.sum(fft * (f - spectral_centroid) ** 2) / np.sum(fft))
        # 新增特征2：峰值因子（峰值/RMS）
        peak_factor = np.max(np.abs(signal2)) / rms
        # 新增特征3：脉冲因子（峰值/均值）
        pulse_factor = np.max(np.abs(signal2)) / np.mean(np.abs(signal2))
        # 新增特征4：能量
        energy = np.sum(signal2 ** 2) / num
        # 新增特征5：小波包能量（时频域特征）
        import pywt
        wp = pywt.WaveletPacket(data=signal2, wavelet='db6', mode='symmetric', maxlevel=3)
        wp_energy = [np.sum(node.data ** 2) for node in wp.get_level(3, 'natural')]
        wp_energy = np.array(wp_energy) / np.sum(wp_energy)  # 归一化
        print(wp_energy)
        data.append([mean,variance,std_dev,rms,skewness,kurtosis,spectral_centroid,zcr,max_freq,spectral_bandwidth,peak_factor,pulse_factor,energy,wp_energy])
    ax.axis('tight')  # 关闭坐标轴
    ax.axis('off')    # 关闭坐标轴显示
    table = ax.table(cellText=data, rowLabels=['正常','液体','机械1','机械2','机械3','人为'],colLabels=['MEAN','VAR','STD','RMS','SKEW','KURT','SPC','ZCR','MF','BAN','RMS','FAC','ENR','WPE'], loc='center')
    plt.show()

def feature_extrctor(signal):
    mean = np.mean(signal)
    variance = np.var(signal)
    std_dev = np.std(signal)
    rms = np.sqrt(np.mean(signal**2))
    skewness = scipy.stats.skew(signal)
    kurtosis = scipy.stats.kurtosis(signal)
    return [mean,variance,std_dev,rms,skewness,kurtosis]

def draw(t,t_sig,f,f_sig,tp,tp_sig,fp,fp_sig,num_show=1000):
    plt.subplot(2,2,1)
    plt.title('origin time-domain')
    plt.plot(t[:num_show],t_sig[:num_show])
    plt.subplot(2,2,2)
    plt.title('origin freq-domain')
    plt.plot(f,f_sig)
    plt.subplot(2,2,3)
    plt.title('processed time-domain')
    plt.plot(tp[:num_show],tp_sig[:num_show])
    plt.subplot(2,2,4)
    plt.title('processed freq-domain')
    plt.plot(fp,fp_sig)
    plt.show()

def draw_example(signal):
    data=signal
    num=data.shape[0]
    t = np.arange(0, num)*T
    f,fft=signal_fft(data,num,T)
    processed_sig1=preprocess_signal(signal,num,t)
    fp1,fftp1=signal_fft(processed_sig1,num,T)

    # processed_sig2=wavelet_proce(processed_sig1)
    # fp2,fftp2=signal_fft(processed_sig2,num,T)
    draw(t,data,f,fft,t,processed_sig1,fp1,fftp1,num_show=800)

if __name__=='__main__':
    # feature_finding(l,sample_frequency,T)
    draw_example(np.load(l[1]))