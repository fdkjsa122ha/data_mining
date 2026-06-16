from init import *
from preprocess import *

def feature_finding(signal,fs=sample_frequency,T=T):
    num=signal.shape[0]
    t = np.arange(0,num)*T
    signal2 =preprocess_signal(signal,num,t)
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
    return [mean,variance,std_dev,rms,skewness,kurtosis,spectral_centroid,zcr,max_freq,spectral_bandwidth,peak_factor,pulse_factor,energy]+list(wp_energy)

if __name__=='__main__':
    print(feature_finding(np.load(l[2])))