from init import *
from convert_to_feature import signal_data,signal_label,aug_signal_data,aug_signal_label

x_train,x_test,y_train,y_test=train_test_split(signal_data,signal_label,test_size=0.5,random_state=42,stratify=signal_label)
x_train=np.append(x_train,aug_signal_data,axis=0)# 新创造的数据不要加到测试集中了
y_train=np.append(y_train,aug_signal_label,axis=0)

if __name__=='__main__':
    print(aug_signal_label.shape)
    print(x_train.shape,x_test.shape,y_train.shape)
    print(np.unique(y_test))