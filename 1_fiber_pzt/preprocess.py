from init import *

def signal_fft(signal,num,T):
    f=np.fft.fftfreq(num,T)[:num//2]# 生成频率轴
    fft=np.abs(np.fft.fft(signal)[:num//2])# 生成fft后的值
    return f,fft

def butt_low_pass(noisy_signal,fs,cutoff=500):
    order = 4  # 滤波器阶数
    b, a = signal.butter(order, cutoff / (0.5 * fs), btype='low')
    # 对信号进行滤波
    return signal.filtfilt(b, a, noisy_signal)

def preprocess_signal(origin_signal,num,t,fs=sample_frequency):
    #去除偏移
    signal1=medfilt(origin_signal,kernel_size=3)#kernel_size不宜太大
    coeffs = np.polyfit(t, origin_signal, deg=7)   
    trend = np.polyval(coeffs, t)
    signal1=signal1-trend
    return butt_low_pass(signal1,fs)

if __name__=="__main__":
    pass
    # orig,num,t=load_signal(l[5])
    # f,fft=signal_fft(orig,num,T)
    # processed=preprocess_signal(orig,num,t)
    # f1,fft1=signal_fft(processed,num,t)
    # plt.plot(f,fft1)
    # plt.show()
    # draw(t,orig,f,fft,t,processed,f1,fft1)