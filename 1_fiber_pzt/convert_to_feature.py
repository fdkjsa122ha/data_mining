from init import *
from feature_extractor import feature_finding

signal_data=[]
signal_label=[]
aug_signal_data=[]
aug_signal_label=[]
data_size=2000#适中即可，太大太小都不好

# 一个很好的操作：数据增强，提高模型的泛化能力
def augment_signal(signal, fs=sample_frequency):
    # 加高斯白噪声
    noise = np.random.normal(0, 0.01 * np.std(signal), signal.shape)
    signal_noise = signal + noise

    # 时间轴轻微拉伸/压缩（重采样）
    stretch_factor = np.random.uniform(0.95, 1.05)
    signal_stretch = resample(signal, int(len(signal) * stretch_factor))
    # 补回原长度
    if len(signal_stretch) < len(signal):
        signal_stretch = np.pad(signal_stretch, (0, len(signal) - len(signal_stretch)), 'edge')
    else:
        signal_stretch = signal_stretch[:len(signal)]

    # 轻微时移
    shift = np.random.randint(-50, 50)
    signal_shift = np.roll(signal, shift)
    return [signal_noise, signal_stretch, signal_shift]

for i in range(len(l)):
    data=np.load(l[i])
    for j in range(int(len(data)/data_size)):
        signal_data.append(feature_finding(data[j*data_size:(j+1)*data_size]))
        signal_label.append(i)
        for sig in augment_signal(data[j*data_size:(j+1)*data_size]):
            aug_signal_data.append(feature_finding(sig))
            aug_signal_label.append(i)


signal_data=np.array(signal_data)
signal_label=np.array(signal_label).reshape(-1,1)
aug_signal_data=np.array(aug_signal_data)
aug_signal_label=np.array(aug_signal_label).reshape(-1,1)
# signal_label=np.where((signal_label == 3)|(signal_label==4), 2, signal_label)
# signal_label=np.where(signal_label == 5, 3, signal_label)
# for _ in range(2*int(signal_label.shape[0]/len(l))):#360变成120
#     delete_index=np.random.choice(np.where(signal_label==2)[0])
#     signal_label=np.delete(signal_label,delete_index)
#     signal_data=np.delete(signal_data,delete_index,axis=0)
# signal_label=np.array(signal_label).reshape(-1,1)

if __name__=="__main__":
    print(signal_label.shape)
    print(signal_data.shape)
    print(np.unique(signal_label))
    # print(np.sum(np.where(signal_label==2,True,0)))
    # print(len(np.where(signal_label==2)[0]))